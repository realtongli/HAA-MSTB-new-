"""Classical and neural baselines of the multi-class benchmark table, as originally run.

The six neural baselines are the original Keras builders. Each network is built and initialized
in TensorFlow under the training seed, its weights are copied into an equivalent PyTorch graph,
and the PyTorch graph is trained on the GPU. Inputs follow the original baseline protocol:
for CICIDS the 78 numeric fields with training medians and training min-max scaling, and for
UNSW-NB15 the 55 encoded inputs (log1p and min-max numeric fields plus indicator columns).
Random Forest and XGBoost use the signed-log CICIDS fields and the same UNSW inputs.
TensorFlow is required only for the neural baselines.
"""

import contextlib
import io

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .preprocessing import signed_log

NEURAL = {"MLP": "mlp", "CNN-Only": "cnn", "BiLSTM-Only": "bilstm", "MSCNN-BiLSTM": "no_haa",
          "MSCNN-BiLSTM+SE": "se", "MSCNN-BiLSTM+Transformer": "transformer"}
CLASSICAL = ("RF", "XGBoost")
BATCH = 256
EPOCHS = 30
PATIENCE = 8


# ----------------------------------------------------------------------------- inputs
def minmax_inputs(raw, train):
    """Training medians and training min-max bounds on the raw CICIDS fields, clipped float32."""
    finite = np.where(np.isfinite(raw), raw, np.nan)
    med = np.nan_to_num(np.nanmedian(finite[train], axis=0))
    clean = np.where(np.isfinite(raw), raw, med)
    low, high = clean[train].min(0), clean[train].max(0)
    return np.clip((clean - low) / np.where(high > low, high - low, 1), 0, 1).astype("float32")


def signed_log_inputs(raw, train):
    """Training medians and signed log1p on the raw CICIDS fields, float32 (tree inputs)."""
    finite = np.where(np.isfinite(raw), raw, np.nan)
    med = np.nan_to_num(np.nanmedian(finite[train], axis=0))
    return signed_log(np.where(np.isfinite(raw), raw, med)).astype(np.float32)


# ----------------------------------------------------------------------------- Keras builders
def cosine_schedule_with_warmup(epoch, lr_max=0.001, lr_min=1e-6, warmup_epochs=3, total_epochs=50):
    if epoch < warmup_epochs:
        return lr_max * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + np.cos(np.pi * progress))


def keras_builders():
    """The original Keras constructors of the six neural baselines, unchanged."""
    import tensorflow as tf
    from tensorflow.keras.layers import (
        Add, BatchNormalization, Bidirectional, Concatenate, Conv1D, Dense, Dropout, Flatten,
        GlobalAveragePooling1D, GlobalMaxPooling1D, Input, LayerNormalization, LSTM, Multiply,
        MultiHeadAttention, Reshape,
    )
    from tensorflow.keras.models import Model

    class ChannelAttention(tf.keras.layers.Layer):
        def __init__(self, reduction_ratio=8, **kwargs):
            super(ChannelAttention, self).__init__(**kwargs)
            self.reduction_ratio = reduction_ratio

        def build(self, input_shape):
            channels = input_shape[-1]
            self.avg_pool = GlobalAveragePooling1D()
            self.max_pool = GlobalMaxPooling1D()
            self.fc1 = Dense(channels // self.reduction_ratio, activation='relu')
            self.fc2 = Dense(channels, activation='sigmoid')
            super(ChannelAttention, self).build(input_shape)

        def call(self, inputs):
            avg_out = self.fc2(self.fc1(self.avg_pool(inputs)))
            max_out = self.fc2(self.fc1(self.max_pool(inputs)))
            out = avg_out + max_out
            return Multiply()([inputs, Reshape((1, -1))(out)])

        def get_config(self):
            config = super(ChannelAttention, self).get_config()
            config.update({'reduction_ratio': self.reduction_ratio})
            return config

    def get_common_input_block(inputs):
        x = Flatten()(inputs)
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Reshape((16, 8))(x)
        return x

    def build_cnn_baseline(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        c1 = Conv1D(64, 1, padding='same', activation='relu')(x)
        c1 = BatchNormalization()(c1)
        c3 = Conv1D(64, 3, padding='same', activation='relu')(x)
        c3 = BatchNormalization()(c3)
        x = Concatenate()([c1, c3])
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_CNN_Only")

    def build_bilstm_baseline(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        x = Dense(128)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = GlobalAveragePooling1D()(x)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_BiLSTM_Only")

    def build_mscnn_bilstm_no_attn(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        c1 = Conv1D(64, 1, padding='same', activation='relu')(x)
        c3 = Conv1D(64, 3, padding='same', activation='relu')(x)
        x = Concatenate()([c1, c3])
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        gap = GlobalAveragePooling1D()(x)
        gmp = GlobalMaxPooling1D()(x)
        x = Concatenate()([gap, gmp])
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_No_Attention")

    def build_mlp_baseline(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        x = Flatten()(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        x = Dense(128, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_MLP")

    def build_mscnn_bilstm_se(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        c1 = Conv1D(64, 1, padding='same', activation='relu')(x)
        c1 = BatchNormalization()(c1)
        c3 = Conv1D(64, 3, padding='same', activation='relu')(x)
        c3 = BatchNormalization()(c3)
        x = Concatenate()([c1, c3])
        x = ChannelAttention(reduction_ratio=8)(x)
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        gap = GlobalAveragePooling1D()(x)
        gmp = GlobalMaxPooling1D()(x)
        x = Concatenate()([gap, gmp])
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_MSCNN_BiLSTM_SE")

    def build_mscnn_bilstm_transformer(input_shape, num_classes):
        inputs = Input(shape=input_shape)
        x = get_common_input_block(inputs)
        c1 = Conv1D(64, 1, padding='same', activation='relu')(x)
        c1 = BatchNormalization()(c1)
        c3 = Conv1D(64, 3, padding='same', activation='relu')(x)
        c3 = BatchNormalization()(c3)
        x = Concatenate()([c1, c3])
        x = Conv1D(128, 3, padding='same', activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = Bidirectional(LSTM(64, return_sequences=True))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.3)(x)
        attention_out = MultiHeadAttention(
            num_heads=4,
            key_dim=16
        )(x, x)
        x = Add()([x, attention_out])
        x = LayerNormalization()(x)
        x = Dropout(0.2)(x)
        gap = GlobalAveragePooling1D()(x)
        gmp = GlobalMaxPooling1D()(x)
        x = Concatenate()([gap, gmp])
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return Model(inputs, outputs, name="Baseline_MSCNN_BiLSTM_Transformer")

    return dict(mlp=build_mlp_baseline, cnn=build_cnn_baseline, bilstm=build_bilstm_baseline,
                no_haa=build_mscnn_bilstm_no_attn, se=build_mscnn_bilstm_se,
                transformer=build_mscnn_bilstm_transformer)


# ----------------------------------------------------------------------------- PyTorch graphs
def _bn(width):
    return nn.BatchNorm1d(width, eps=.001, momentum=.01)


class KerasBaseline(nn.Module):
    """PyTorch forward graph equivalent to each Keras builder."""

    def __init__(self, key, features, classes):
        super().__init__()
        self.key = key
        self.projection = nn.Linear(features, 128)
        self.input_bn = _bn(128)
        if key == "mlp":
            self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.ReLU(), _bn(b), nn.Dropout(p))
                                     for a, b, p in [(128, 512, .3), (512, 256, .3), (256, 128, .2)])
            self.output = nn.Linear(128, classes)
            return
        if key == "bilstm":
            self.expand = nn.Linear(8, 128)
        else:
            self.c1 = nn.Conv1d(8, 64, 1)
            self.c3 = nn.Conv1d(8, 64, 3, padding=1)
            if key != "no_haa":
                self.b1, self.b3 = _bn(64), _bn(64)
            if key == "se":
                self.squeeze, self.excite = nn.Linear(128, 16), nn.Linear(16, 128)
            self.fusion, self.fusion_bn = nn.Conv1d(128, 128, 3, padding=1), _bn(128)
        if key != "cnn":
            self.recurrent = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
            # Keras LSTM has one bias per direction; keep the redundant PyTorch bias at zero.
            self.recurrent.bias_hh_l0.requires_grad_(False)
            self.recurrent.bias_hh_l0_reverse.requires_grad_(False)
            self.recurrent_bn = _bn(128)
        if key == "transformer":
            self.attn = nn.ModuleList(nn.Linear(128, 64) for _ in range(3))
            self.merge_heads = nn.Linear(64, 128)
            self.layer_norm = nn.LayerNorm(128, eps=.001)
        self.hidden = nn.Linear(128 if key in {"cnn", "bilstm"} else 256, 256)
        self.output = nn.Linear(256, classes)

    def forward(self, x):
        x = self.input_bn(self.projection(x).relu())
        if self.key == "mlp":
            for layer in self.mlp:
                x = layer(x)
            return self.output(x)
        x = x.reshape(-1, 16, 8)
        if self.key == "bilstm":
            x = self.expand(x)
        else:
            x = x.transpose(1, 2)
            a, b = self.c1(x).relu(), self.c3(x).relu()
            if self.key != "no_haa":
                a, b = self.b1(a), self.b3(b)
            x = torch.cat((a, b), dim=1)
            if self.key == "se":
                avg = self.excite(self.squeeze(x.mean(2)).relu()).sigmoid()
                maximum = self.excite(self.squeeze(x.amax(2)).relu()).sigmoid()
                x = x * (avg + maximum).unsqueeze(-1)
            x = F.dropout(self.fusion_bn(self.fusion(x).relu()), .2, self.training).transpose(1, 2)
        if self.key != "cnn":
            x = self.recurrent(x.contiguous())[0]
            x = F.dropout(self.recurrent_bn(x.transpose(1, 2)), .3, self.training).transpose(1, 2)
        if self.key == "transformer":
            q, k, v = (p(x).reshape(-1, 16, 4, 16).transpose(1, 2) for p in self.attn)
            attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(-1, 16, 64)
            x = F.dropout(self.layer_norm(x + self.merge_heads(attended)), .2, self.training)
        pooled = x.mean(1) if self.key in {"cnn", "bilstm"} else torch.cat((x.mean(1), x.amax(1)), 1)
        return self.output(F.dropout(self.hidden(pooled).relu(), .3, self.training))


@torch.no_grad()
def copy_keras_weights(model, original):
    layers = {}
    for layer in original.layers:
        layers.setdefault(type(layer).__name__, []).append(layer)

    def assign(tensor, value):
        tensor.copy_(torch.as_tensor(np.ascontiguousarray(value)))

    def load_dense(target, values):
        kernel, bias = values
        assign(target.weight, kernel.reshape(target.in_features, target.out_features).T)
        assign(target.bias, bias.reshape(-1))

    def load_bn(target, layer):
        for tensor, value in zip((target.weight, target.bias, target.running_mean, target.running_var),
                                 layer.get_weights()):
            assign(tensor, value)

    key = model.key
    dense, norms = [model.projection], [model.input_bn]
    if key == "mlp":
        dense.extend(v[0] for v in model.mlp)
        norms.extend(v[2] for v in model.mlp)
    else:
        if key == "bilstm":
            dense.append(model.expand)
        else:
            for conv, layer in zip((model.c1, model.c3, model.fusion), layers["Conv1D"], strict=True):
                w, b = layer.get_weights()
                assign(conv.weight, w.transpose(2, 1, 0))
                assign(conv.bias, b)
            if key != "no_haa":
                norms.extend([model.b1, model.b3])
            norms.append(model.fusion_bn)
            if key == "se":
                se = layers["ChannelAttention"][0]
                load_dense(model.squeeze, se.fc1.get_weights())
                load_dense(model.excite, se.fc2.get_weights())
        if key != "cnn":
            rnn = layers["Bidirectional"][0]
            for suffix, layer in (("", rnn.forward_layer), ("_reverse", rnn.backward_layer)):
                kernel, recurrent, bias = layer.get_weights()
                assign(getattr(model.recurrent, "weight_ih_l0" + suffix), kernel.T)
                assign(getattr(model.recurrent, "weight_hh_l0" + suffix), recurrent.T)
                assign(getattr(model.recurrent, "bias_ih_l0" + suffix), bias)
                getattr(model.recurrent, "bias_hh_l0" + suffix).zero_()
            norms.append(model.recurrent_bn)
        if key == "transformer":
            attention = layers["MultiHeadAttention"][0].get_weights()
            for i, target in enumerate([*model.attn, model.merge_heads]):
                load_dense(target, attention[2 * i:2 * i + 2])
            w, b = layers["LayerNormalization"][0].get_weights()
            assign(model.layer_norm.weight, w)
            assign(model.layer_norm.bias, b)
        dense.append(model.hidden)
    dense.append(model.output)
    for target, layer in zip(dense, layers["Dense"], strict=True):
        load_dense(target, layer.get_weights())
    for target, layer in zip(norms, layers["BatchNormalization"], strict=True):
        load_bn(target, layer)


def init_from_keras(key, seed, width, classes, device):
    """Build the Keras network under the seed, copy its weights and check the forward pass."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        reference = keras_builders()[key]((width,), classes)
    torch.manual_seed(seed)
    model = KerasBaseline(key, width, classes)
    copy_keras_weights(model, reference)
    model.eval()
    probe = np.random.default_rng(5901).normal(size=(32, width)).astype("float32")
    expected = reference(probe, training=False).numpy()
    with torch.inference_mode():
        observed = model(torch.from_numpy(probe)).softmax(1).numpy()
    np.testing.assert_allclose(expected, observed, atol=2e-6, rtol=2e-5)
    count = sum(int(np.prod(v.shape)) for v in reference.trainable_weights)
    assert count == sum(v.numel() for v in model.parameters() if v.requires_grad)
    del reference
    return model.to(device), count


@torch.inference_mode()
def _predict(model, x):
    model.eval()
    return torch.cat([model(batch).softmax(1) for batch in x.split(BATCH)])


def train_neural(key, seed, x, y, roles, device):
    """Adam with the original warm-up cosine schedule and focal loss, at most 30 epochs,
    early stopping on validation accuracy with patience 8. Returns test probabilities."""
    model, params = init_from_keras(key, seed, x.shape[1], int(y.max()) + 1, device)
    x, y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, eps=1e-7, fused=device.type == "cuda")
    train_ids = torch.tensor(roles["train"], device=device)
    val_ids = torch.tensor(roles["val"], device=device)
    rng = np.random.default_rng(seed)
    best, best_epoch, best_state = -1, 0, None
    for epoch in range(EPOCHS):
        lr = float(cosine_schedule_with_warmup(epoch, total_epochs=EPOCHS))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = train_ids[torch.as_tensor(rng.permutation(len(train_ids)), device=device)]
        for batch in order.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(x[batch])
            p = logits.float().softmax(1).gather(1, y[batch, None]).clamp(1e-7, 1 - 1e-7)
            loss = (-.25 * (1 - p).square() * p.log()).mean()
            loss.backward()
            optimizer.step()
        correct = (_predict(model, x[val_ids]).argmax(1) == y[val_ids]).sum().item()
        if correct > best:
            best, best_epoch = correct, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch + 1 - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    test_ids = torch.tensor(roles["test"], device=device)
    return _predict(model, x[test_ids]).cpu().numpy(), params, best_epoch


def fit_classical(name, seed, x, y, roles):
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    if name == "RF":
        model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=3)
    else:
        model = XGBClassifier(n_estimators=100, random_state=seed, tree_method="hist", n_jobs=4)
    model.fit(x[roles["train"]], y[roles["train"]])
    return model.predict_proba(x[roles["test"]])


def deterministic_backend(device):
    """Settings of the recorded runs."""
    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        import tensorflow as tf

        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except (ImportError, RuntimeError):
        pass
