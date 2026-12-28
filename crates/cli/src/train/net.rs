//! GPU training and quantization. Matrices are stored in reader order.
use super::*;
use burn::{
    optim::{AdamConfig, Optimizer},
    tensor::{
        IndexingUpdateOp, Int, Tensor, TensorData,
        activation::{log_softmax, relu},
    },
};
use tablebase_probe::compression::train::{D, H, INPUTS};

type Layers = [Tensor<2>; 5];

// Straight-through rounding keeps the gradient of floating-point weights.
fn round(x: Tensor<2>) -> Tensor<2> {
    let value = x.clone().detach();
    x + (value.clone().round() - value)
}

// Absorb each embedding scale into the next matrix. The last three
// logits need a common scale because the reader compares them directly.
fn quantized([e, w, b, h, o]: Layers) -> (Layers, Tensor<2>) {
    let scale = e.clone().detach().abs().max_dim(0).clamp_min(0.01).recip() * 126.;
    let embedding = round(e * scale.clone());
    let w = w / scale;
    let scale = w.clone().detach().abs().max_dim(1).clamp_min(1e-7).recip() * 126.;
    let mid = round(w * scale.clone());
    let scale = scale.transpose();
    let bias = round(b * scale.clone());
    let h = h / (scale / 64.);
    let scale = h
        .clone()
        .detach()
        .abs()
        .max()
        .clamp_min(1e-7)
        .recip()
        .reshape([1, 1])
        * 126.;
    let head = round(h * scale.clone());
    let output = round(o * scale.clone());
    ([embedding, mid, bias, head, output], scale)
}

fn forward(weights: Layers, x: Tensor<2>, qat: bool) -> Tensor<2> {
    let (layers, scale) = if qat {
        let (q, s) = quantized(weights);
        (q, Some(s))
    } else {
        (weights, None)
    };
    let [e, w, b, h, o] = layers;
    let v = relu(x.matmul(e));
    let mut v = relu(v.matmul(w.transpose()) + b);
    if qat {
        v = round(v / 64.).clamp_max(32767.);
    }
    let logits = v.matmul(h.transpose()) + o;
    if let Some(scale) = scale {
        logits / scale
    } else {
        logits
    }
}

fn export(weights: Layers) -> Result<Vec<u8>> {
    let (q, _) = quantized(weights);
    let mut out = Vec::new();
    for (i, tensor) in q.into_iter().enumerate() {
        let bias = i == 2 || i == 4;
        for x in tensor.into_data().try_to_vec::<f32>()? {
            if !x.is_finite() || x.abs() > if bias { (1 << 29) as f32 } else { 127. } {
                return Err("invalid quantized parameter".into());
            }
            if bias {
                out.extend((x as i32).to_le_bytes())
            } else {
                out.push(x as i8 as u8)
            }
        }
    }
    Ok(out)
}

pub(super) fn fit(
    config: &Config,
    mut sample: impl FnMut(&mut Rng, &mut [u16; 25]) -> (usize, usize),
) -> Result<Vec<u8>> {
    let dev = &config.device;
    let mut rng = Rng::with_seed(config.seed);
    let mut init = |rows, cols, bound: f32| {
        let values = (0..rows * cols)
            .map(|_| (2. * rng.f32() - 1.) * bound)
            .collect::<Vec<_>>();
        Tensor::from_data(TensorData::new(values, [rows, cols]), dev)
    };
    let mut weights = [
        init(INPUTS, H, 0.04 * 3f32.sqrt()),
        init(D, H, 1. / (H as f32).sqrt()),
        Tensor::zeros([1, D], dev),
        init(3, D, 1. / (D as f32).sqrt()),
        Tensor::zeros([1, 3], dev),
    ]
    .map(Tensor::require_grad);
    let adam = AdamConfig::new().with_epsilon(1e-8).build();
    let mut states = [const { None }; 5];
    let mut rates = [0.005, 0.009, 0.009, 0.016, 0.016];
    let batch = config.batch;
    let start = std::time::Instant::now();
    for step in 0..config.steps {
        if [56, 80, 93].map(|p| config.steps * p / 100).contains(&step) && step > 0 {
            for rate in &mut rates {
                *rate *= 0.35;
            }
        }
        let mut ids = Vec::with_capacity(batch * 25);
        let mut targets = vec![0f32; batch * 3];
        for y in targets.as_chunks_mut::<3>().0 {
            let mut f = [0; 25];
            let (count, label) = sample(&mut rng, &mut f);
            ids.extend(f[..count].iter().copied().map(i32::from));
            y[label] = 1.;
        }
        // Disjoint feature ranges make each row multi-hot without duplicates.
        let shape = [batch, ids.len() / batch];
        let ids = Tensor::<2, Int>::from_data(TensorData::new(ids, shape), dev);
        let x = Tensor::zeros([batch, INPUTS], dev).scatter(
            1,
            ids,
            Tensor::ones(shape, dev),
            IndexingUpdateOp::Add,
        );
        let y = Tensor::from_data(TensorData::new(targets, [batch, 3]), dev);
        let qat = step >= config.steps - (config.steps / 10).clamp(1, 10000);
        let logits = forward(weights.clone(), x, qat);
        let ce = (log_softmax(logits, 1) * y).sum_dim(1).neg();
        let loss = if step * 100 >= config.steps * 72 {
            ((ce * (-0.35)).exp() - 1.) / (-0.35)
        } else {
            ce
        }
        .mean();
        let mut grads = loss.backward();
        for (i, w) in weights.iter_mut().enumerate() {
            let grad = w.grad_remove(&mut grads).ok_or("missing gradient")?;
            let (v, state) = adam.step(rates[i], w.clone().inner(), grad, states[i].take());
            *w = Tensor::from_inner(v).require_grad();
            states[i] = state;
        }
        if step == 0 || (step + 1) % 1000 == 0 || step + 1 == config.steps {
            eprintln!(
                "step {}/{} loss {:.5} QAT {qat} {:.2?}",
                step + 1,
                config.steps,
                loss.into_scalar::<f32>(),
                start.elapsed()
            );
        }
    }
    export(weights.map(Tensor::inner))
}
