import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DT = torch.float64
SIDE = 160
SCALE = 1.125
C = (4, 6)
P = (12, 16)
H = (16, 12)
N = 8
ITERS = 4
STEP = 2.0
DECAY = 0.65
K = 4
JP = 0.625
JS = 0.375


def _inputs(seed):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    def rand(*shape):
        return torch.rand(shape, generator=g, dtype=DT, device='cpu')
    pos = torch.tensor([116., 148.], dtype=DT) + 0.8 * (rand(2) - 0.5)
    base = torch.tensor([45., 55.], dtype=DT) + 5 * (rand(2) - 0.5)
    motion = torch.tensor([-3.7, 5.4], dtype=DT) + 1.6 * (rand(2) - 0.5)
    center = (SIDE - 1) / 2 + (pos - pos.round()) / SCALE
    features = []
    for stride, channels in zip((8, 16), C):
        axis = torch.arange(SIDE // stride, dtype=DT) * stride
        yy, xx = torch.meshgrid(axis, axis, indexing='ij')
        phase = rand(channels, 1, 1) * (2 * math.pi)
        amp = 0.7 + rand(channels, 1, 1)
        freq = 0.06 + 0.09 * rand(channels, 1, 1)
        frames = []
        for t in range(3):
            cy, cx = center + t * motion
            y, x = yy - cy, xx - cx
            blob = torch.exp(-0.5 * ((y / (0.38 * base[0])) ** 2 + (x / (0.38 * base[1])) ** 2))
            texture = 1 + 0.32 * torch.sin(freq * x + phase) + 0.23 * torch.cos(freq * y - phase)
            bg = 0.06 * torch.sin(0.053 * xx + 0.071 * yy + phase)
            frames.append(amp * blob * texture + bg)
        features.append(torch.stack(frames).contiguous())
    shapes = {
        'conv3_1r': (128, C[0], 3, 3),
        'conv3_1t': (256, C[0], 3, 3),
        'conv3_2t': (P[0], 256, 3, 3),
        'fc3_1r': (256, 128, 3, 3),
        'conv4_1r': (256, C[1], 3, 3),
        'conv4_1t': (256, C[1], 3, 3),
        'conv4_2t': (P[1], 256, 3, 3),
        'fc34_3r': (P[0], 512, 1, 1),
        'fc34_4r': (P[1], 512, 1, 1),
        'fc3_rt': (H[0], P[0] * 25),
        'fc4_rt': (H[1], P[1] * 9),
        'iou_predictor': (1, sum(H))
    }
    weights = {}
    for name, shape in shapes.items():
        fan = math.prod(shape[1:])
        z = torch.randn(shape, dtype=DT, generator=g)
        if name == 'iou_predictor':
            weights[name] = (0.5 + z.abs()) / fan
        else:
            weights[name] = z * math.sqrt(1.6 / fan) + 0.55 / fan
    jitter_seed = int(torch.randint(1, 2**31 - 1, (1,), generator=g).item())
    return features, weights, pos, base, jitter_seed


def _axis_integral(start, length, bins, count):
    # 每个单位区间内插值是线性的，分段中点积分精确。
    edges = start[:, None] + length[:, None] * (torch.arange(bins + 1, dtype=DT) / bins)
    left = edges[:, :-1, None]
    right = edges[:, 1:, None]
    knots = torch.arange(-1, count + 1, dtype=DT)
    cuts = torch.minimum(torch.maximum(knots, left), right)
    a, b = cuts[..., :-1], cuts[..., 1:]
    mass = (b - a) / (right - left)
    frac = (a + b) * 0.5 - knots[:-1]
    return (mass * frac)[..., :-1] + (mass * (1 - frac))[..., 1:]


def _integrate(feature, boxes, bins, stride):
    x, y, w, h = (boxes / stride).unbind(1)
    wx = _axis_integral(x, w, bins, feature.shape[-1])
    wy = _axis_integral(y, h, bins, feature.shape[-2])
    return (wy[:, None] @ feature[0]) @ wx[:, None].transpose(-1, -2)


def _cpu_network(features, weights, ref_box):
    norm = 1.0 / math.sqrt(1.0 + 1e-5)
    def conv(name, x, padding=1):
        return torch.relu(F.conv2d(x, weights[name], padding=padding) * norm)
    def linear(name, x):
        return torch.relu(F.linear(x.flatten(1), weights[name]) * norm)
    f3, f4 = features
    r3 = _integrate(conv('conv3_1r', f3[:1]), ref_box, 3, 8)
    r4 = _integrate(conv('conv4_1r', f4[:1]), ref_box, 1, 16)
    joined = torch.cat((conv('fc3_1r', r3, 0), r4), dim=1)
    m3 = conv('fc34_3r', joined, 0)
    m4 = conv('fc34_4r', joined, 0)
    t3 = conv('conv3_2t', conv('conv3_1t', f3[1:])) * m3
    t4 = conv('conv4_2t', conv('conv4_1t', f4[1:])) * m4
    def score(frame, boxes):
        a = linear('fc3_rt', _integrate(t3[frame:frame+1], boxes, 5, 8))
        b = linear('fc4_rt', _integrate(t4[frame:frame+1], boxes, 3, 16))
        return F.linear(torch.cat((a, b), 1), weights['iou_predictor']).reshape(-1)
    return (m3, m4), score


def _cpu_proposals(box, g):
    # 上游随机扰动由默认浮点类型生成。
    factor = box[2:].prod().sqrt() * torch.tensor([JP, JP, JS, JS], dtype=torch.float32)
    noise = (torch.rand((N, 4), generator=g, dtype=torch.float32) - 0.5) * factor
    size = torch.maximum(box[2:] + noise[:, 2:], box[2:].min() / 3)
    center = box[:2] + box[2:] * 0.5 + noise[:, :2]
    return torch.cat((box[None], torch.cat((center - size * 0.5, size), 1)), 0)


def _cpu_optimize(score, initial):
    boxes = initial.clone()
    rate = torch.full((len(boxes), 1), STEP, dtype=DT)
    previous = torch.full((len(boxes),), -float('inf'), dtype=DT)
    delta = torch.zeros_like(boxes)
    eps = 1e-5
    offsets = torch.eye(4, dtype=DT) * eps
    initial_score = score(boxes)
    for _ in range(ITERS):
        values = score(boxes)
        plus = boxes[None] + offsets[:, None]
        minus = boxes[None] - offsets[:, None]
        samples = torch.cat((plus, minus), 0).reshape(-1, 4)
        v = score(samples).reshape(8, -1)
        grad = ((v[:4] - v[4:]) / (2 * eps)).T
        accept = (values > previous)[:, None]
        rate = torch.where(accept, rate, rate * DECAY)
        dimensions = boxes[:, [2, 3, 2, 3]]
        delta = torch.where(accept, rate * dimensions * grad, -delta)
        boxes = boxes + delta
        previous = values
    return initial_score, boxes, values, score(boxes)


def _pack(parts):
    result = torch.cat([v.detach().reshape(-1).to(dtype=DT) for v in parts])
    if result.numel() > 4194304 or not torch.isfinite(result).all().item():
        raise RuntimeError('输出规模或有限性异常')
    return result


def reference(seed):
    with torch.no_grad():
        features, weights, pos, base, jitter_seed = _inputs(seed)
        sample = pos.round()
        size = base * SCALE
        def to_box():
            wh = (size / SCALE).flip(0)
            xy = ((pos - sample) / SCALE).flip(0) + SIDE / 2 - wh / 2
            return torch.cat((xy, wh))
        ref_box = to_box().reshape(1, 4)
        modulation, predict = _cpu_network(features, weights, ref_box)
        parts = [ref_box, *modulation]
        g = torch.Generator(device='cpu').manual_seed(jitter_seed)
        for frame in range(2):
            initial = _cpu_proposals(to_box(), g)
            score = lambda boxes: predict(frame, boxes)
            before, boxes, last, after = _cpu_optimize(score, initial)
            parts.extend((before, boxes, boxes - initial, last, after))
            valid_boxes = boxes.clone()
            valid_boxes[:, 2:] = valid_boxes[:, 2:].clamp_min(1)
            ratio = valid_boxes[:, 2] / valid_boxes[:, 3]
            valid = (ratio > 1 / 6) & (ratio < 6)
            if not valid.any().item():
                raise RuntimeError('无有效候选框')
            selected = torch.argsort(last[valid], descending=True)[:K]
            best = valid_boxes[valid][selected].mean(0)
            pos = sample + SCALE * (best[:2] + best[2:] / 2 - (SIDE - 1) / 2).flip(0)
            size = SCALE * best[2:].flip(0)
            scale = (size.prod() / base.prod()).sqrt()
            parts.extend((pos, size, scale))
        return _pack(parts)


def _set_weights(model, weights):
    with torch.no_grad():
        for name, weight in weights.items():
            block = getattr(model, name)
            layers = [m for m in block.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
            if len(layers) != 1 or tuple(layers[0].weight.shape) != tuple(weight.shape):
                raise RuntimeError('上游层结构不匹配 ' + name)
            layer = layers[0]
            layer.weight.copy_(weight)
            if layer.bias is not None:
                layer.bias.zero_()
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.running_mean.zero_()
                m.running_var.fill_(1)
                if m.affine:
                    m.weight.fill_(1)
                    m.bias.zero_()
    model.eval().requires_grad_(False)


class _FeatureStore:
    def get_unique_attribute(self, name):
        return getattr(self, name)


def candidate(seed):
    from ltr.models.bbreg.atom_iou_net import AtomIoUNet
    from pytracking.tracker.atom.atom import ATOM
    from pytracking.utils.params import TrackerParams

    class RecordedATOM(ATOM):
        # 只记录真实上游优化器的输入输出，不改变优化或排序。
        def optimize_boxes(self, iou_features, init_boxes):
            initial = init_boxes.detach().clone().to(self.params.device)
            with torch.no_grad():
                before = self.iou_predictor.predict_iou(self.target_feat, iou_features, initial[None]).reshape(-1)
            boxes, last = super().optimize_boxes(iou_features, init_boxes)
            final = boxes.detach().clone().to(self.params.device)
            with torch.no_grad():
                after = self.iou_predictor.predict_iou(self.target_feat, iou_features, final[None]).reshape(-1)
            self.record = (before, final, final - initial, last.to(self.params.device), after)
            return boxes, last

    with torch.inference_mode(False), torch.enable_grad(), torch.random.fork_rng(devices=[]):
        features, weights, pos, base, jitter_seed = _inputs(seed)
        device = torch.device('cuda', torch.cuda.current_device())
        net = AtomIoUNet(input_dim=C, pred_input_dim=P, pred_inter_dim=H).to(dtype=DT)
        _set_weights(net, weights)
        net = net.to(device)
        gpu_features = [x.to(device) for x in features]
        store = _FeatureStore()
        store.iou_predictor = net
        store.iounet_backbone_features = [x[:1] for x in gpu_features]
        params = TrackerParams()
        params.device = device
        params.features = store
        params.iounet_augmentation = False
        params.num_init_random_boxes = N
        params.box_jitter_pos = JP
        params.box_jitter_sz = JS
        params.box_refinement_step_length = STEP
        params.box_refinement_step_decay = DECAY
        params.box_refinement_iter = ITERS
        params.box_refinement_space = 'default'
        params.maximal_aspect_ratio = 6.0
        params.iounet_k = K
        params.use_iounet_pos_for_learning = True
        tracker = RecordedATOM(params)
        tracker.pos = pos.clone()
        tracker.target_sz = base * SCALE
        tracker.base_target_sz = base.clone()
        tracker.target_scale = SCALE
        tracker.iou_img_sample_sz = torch.full((2,), SIDE, dtype=DT)
        sample = pos.round()
        tracker.init_iou_net()
        with torch.no_grad():
            store.iounet_features = net.get_iou_feat([x[1:] for x in gpu_features])
        if not all(x.is_cuda for x in tracker.target_feat):
            raise RuntimeError('参考帧特征未在 GPU 上计算')
        parts = [tracker.iou_target_box.to(device), *tracker.target_feat]
        torch.default_generator.manual_seed(jitter_seed)
        for frame in range(2):
            tracker.refine_target_box(sample, SCALE, frame, update_scale=True)
            if not all(x.is_cuda for x in tracker.record):
                raise RuntimeError('候选框评分输出设备异常')
            parts.extend(tracker.record)
            parts.extend((tracker.pos_iounet.to(device), tracker.target_sz.to(device), tracker.target_scale.to(device)))
        result = _pack(parts)
        if not result.is_cuda:
            raise RuntimeError('候选结果必须位于 GPU')
        return result
