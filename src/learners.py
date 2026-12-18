"""Four learning mechanisms; no access to query labels or task semantics."""
import copy
import time
import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

# ================
# Utils
# ================
@dataclass
class Result:
    predictions:  list
    adaptation_s: float
    inference_s:  float
    details:      dict

def synchronize(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)

def clock(device):
    synchronize(device)
    return time.perf_counter()

def load_images(paths, transform, device):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(transform(image.convert('RGB')))
    return torch.stack(images).to(device)

def cnn_transform(image):
    pixels = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    return torch.from_numpy(pixels.transpose(2, 0, 1) / 127.5 - 1)

# ================
# Tiny CNN
# ================
class TinyCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.network(x)

def train_steps(model, x, y, steps, lr):
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(x).argmax(1).cpu().tolist()

class CNNLearner:
    def __init__(self, device, steps=25, lr=.003):
        self.device, self.steps, self.lr = device, steps, lr

    def run(self, episode):
        start = clock(self.device)
        torch.manual_seed(episode['seed'])
        model = TinyCNN(len(episode['classes'])).to(self.device)
       
        x = load_images(episode['support'], cnn_transform, self.device)
        y = torch.as_tensor(episode['labels'], device=self.device)
        train_steps(model, x, y, self.steps, self.lr)
       
        middle = clock(self.device)
        query  = load_images(episode['query'], cnn_transform, self.device)
        labels = predict(model, query)
        end    = clock(self.device)
        return Result(labels, middle - start, end - middle, {'trainable_parameters': sum(p.numel() for p in model.parameters())})

# ================
# ResNet-18 BackBone
# ================
class ResNetBackbone:
    def __init__(self, device, image_size=224, pretrained=True):
        from torchvision import transforms
        from torchvision.models import ResNet18_Weights, resnet18

        self.device = device
        model       = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True), transforms.ToTensor(),
            transforms.Normalize(mean=(.485, .456, .406), std=(.229, .224, .225))
        ])
        
        # Resize the whole image, rather than center crop: border information may define the task.
        self.trunk = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                                   model.layer1, model.layer2, model.layer3).to(device).eval()
        self.last  = model.layer4.to(device).eval()
        self.trunk.requires_grad_(False)
        self.last.requires_grad_(False)

    def early_features(self, paths):
        x = load_images(paths, self.transform, self.device)
        with torch.no_grad():
            return self.trunk(x)

    def embeddings(self, paths):
        with torch.no_grad():
            z = self.last(self.early_features(paths))
            z = F.adaptive_avg_pool2d(z, (1, 1)).flatten(1)
            return F.normalize(z, dim=1).cpu().numpy()

class FeatureLearner:
    def __init__(self, backbone, regularization=1.0):
        self.backbone, self.regularization = backbone, regularization

    def run(self, episode):
        from sklearn.linear_model import LogisticRegression

        start = clock(self.backbone.device)
        z     = self.backbone.embeddings(episode['support'])
        model = LogisticRegression(C=self.regularization, max_iter=500, solver='lbfgs')
        model.fit(z, episode['labels'])
        
        middle = clock(self.backbone.device)
        query = self.backbone.embeddings(episode['query'])
        labels = model.predict(query).tolist()
        end = clock(self.backbone.device)
        
        return Result(labels, middle - start, end - middle,
                      {'trainable_parameters': int(model.coef_.size + model.intercept_.size), 'optimizer_iterations': int(model.n_iter_.max())})

class RetrievalLearner:
    def __init__(self, backbone):
        self.backbone = backbone
        
    def embed(self, paths):
        return self.backbone.embeddings(paths)

    def run(self, episode):
        start = clock(self.backbone.device)
        z     = self.embed(episode['support'])
        
        prototypes = np.stack([z[episode['labels'] == c].mean(0) for c in range(len(episode['classes']))])
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
       
        middle = clock(self.backbone.device)
        query  = self.embed(episode['query'])
        labels = (query @ prototypes.T).argmax(1).tolist()
        end    = clock(self.backbone.device)
        return Result(labels, middle - start, end - middle, {'trainable_parameters': 0})

class FineTuneLearner:
    def __init__(self, backbone, steps=10, lr=.0001):
        self.backbone, self.steps, self.lr = backbone, steps, lr

    def run(self, episode):
        device = self.backbone.device
        start  = clock(device)
        torch.manual_seed(episode['seed'])
        
        # Copy the last residual stage so no task or budget can change the shared prior.
        last  = copy.deepcopy(self.backbone.last).requires_grad_(True)
        model = nn.Sequential(last, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(512, len(episode['classes']))).to(device)
        model.train()
        
        # Freeze batch-normalization running statistics; tiny support sets are unreliable.
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        
        x = self.backbone.early_features(episode['support'])
        y = torch.as_tensor(episode['labels'], device=device)
        train_steps(model, x, y, self.steps, self.lr)
        
        middle = clock(device)
        query  = self.backbone.early_features(episode['query'])
        labels = predict(model, query)
        end    = clock(device)
        return Result(labels, middle - start, end - middle,
                      {'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)})
        
# ================
# Meta-ICL - Transformer (Synthetic latent tasks and a frozen, context-conditioned learner)
# ================

TASK_TYPES         = ('linear', 'clusters', 'nonlinear')
CHECKPOINT_VERSION = 1

class ContextTransformer(nn.Module):
    def __init__(self, feature_dim=512, hidden_dim=128, layers=2, heads=4, max_classes=5):
        super().__init__()
        self.max_classes           = max_classes
        self.feature_scale         = math.sqrt(feature_dim)
        self.image_projection      = nn.Linear(feature_dim, hidden_dim)
        self.label_embedding       = nn.Embedding(max_classes + 1, hidden_dim)
        self.similarity_projection = nn.Linear(1, hidden_dim)
        
        block        = nn.TransformerEncoderLayer(hidden_dim, heads, dim_feedforward=2 * hidden_dim, dropout=0.0, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.head    = nn.Linear(hidden_dim, max_classes)

    def forward(self, support, labels, queries, n_classes):
        # One independent context per query: no query-to-query attention or positions.
        batch, n_support, _ = support.shape
        n_query             = queries.shape[1]
        context             = self.image_projection(support * self.feature_scale) + self.label_embedding(labels)
        query               = self.image_projection(queries * self.feature_scale) + self.label_embedding.weight[self.max_classes]
        
        # Give attention a relational cue; the model learns how to use it across tasks.
        similarity = F.normalize(queries, dim=-1) @ F.normalize(support, dim=-1).transpose(1, 2)
        similarity = similarity - similarity.mean(dim=-1, keepdim=True)
        similarity = similarity / similarity.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(.01)
        
        context = context[:, None] + self.similarity_projection(similarity[..., None])
        tokens  = torch.cat((context, query[:, :, None]), dim=2)
        tokens  = tokens.reshape(batch * n_query, n_support + 1, -1)
        output  = self.encoder(tokens)[:, -1]
        return self.head(output).reshape(batch, n_query, self.max_classes)[..., :n_classes]

def synthetic_episode(batch, n_support, n_query, n_classes, kind, device, feature_dim=512, latent_dim=8):
    """ Fresh tasks, balanced support sets and independent queries.
        Random projections produce positive, unit-normalized vectors, like ResNet18 outputs.
        No image data or benchmark labels enter this generator.
    """
    if kind not in TASK_TYPES or not 2 <= n_classes <= n_support or latent_dim < 2:
        raise ValueError('Invalid synthetic episode configuration.')
    
    permutation = torch.rand(batch, n_classes, device=device).argsort(dim=1)
    order       = torch.rand(batch, n_support, device=device).argsort(dim=1)
    
    support_classes = (torch.arange(n_support, device=device) % n_classes).expand(batch, -1)
    support_classes = support_classes.gather(1, order)
    query_classes   = torch.randint(n_classes, (batch, n_query), device=device)
    classes         = torch.cat((support_classes, query_classes), dim=1)
    
    count   = n_support + n_query
    factors = torch.randn(batch, count, latent_dim, device=device)

    if kind == 'clusters':
        centers = torch.randn(batch, n_classes, latent_dim, device=device)
        noise   = .25 + .65 * torch.rand(batch, 1, 1, device=device)
        factors = centers.gather(1, classes[..., None].expand(-1, -1, latent_dim)) + noise * factors
    else:
        # Angular sectors give linear argmax boundaries in the underlying factor space.
        angle = (classes + torch.rand(batch, count, device=device)) * (2 * math.pi / n_classes)
        if kind == 'nonlinear':
            # Two opposing sectors per class make a nonlinear periodic boundary.
            angle = (angle + 2 * math.pi * torch.randint(2, (batch, count), device=device)) / 2
        
        radius          = (-2 * torch.rand(batch, count, device=device).clamp_min(1e-7).log()).sqrt()
        factors[..., 0] = radius * angle.cos()
        factors[..., 1] = radius * angle.sin()

    projection = torch.randn(batch, latent_dim, feature_dim, device=device) / math.sqrt(latent_dim)
    offset     = .2 + 1.3 * torch.rand(batch, 1, feature_dim, device=device)
    scale      = .3 + .7 * torch.rand(batch, 1, 1, device=device)
    
    z      = offset + scale * (factors @ projection) + .05 * torch.randn(batch, count, feature_dim, device=device)
    z      = F.normalize(z.relu(), dim=-1)
    labels = permutation.gather(1, classes)
    return z[:, :n_support], labels[:, :n_support], z[:, n_support:], labels[:, n_support:]

def load_meta_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['format_version'] != CHECKPOINT_VERSION:
        raise ValueError('Unsupported Meta-ICL checkpoint version.')
   
    model = ContextTransformer(**checkpoint['architecture'])
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(device).eval().requires_grad_(False)
    return model, checkpoint['training']

class MetaICLLearner:
    def __init__(self, backbone, checkpoint):
        self.backbone             = backbone
        self.model, self.training = load_meta_model(checkpoint, backbone.device)

    def run(self, episode):
        device    = self.backbone.device
        n_classes = len(episode['classes'])
        
        if n_classes > self.model.max_classes:
            raise ValueError('Task has more classes than the Meta-ICL checkpoint supports.')
        
        start = clock(device)
        with torch.no_grad():
            support = torch.as_tensor(self.backbone.embeddings(episode['support']), device=device).unsqueeze(0)
            labels  = torch.as_tensor(episode['labels'], dtype=torch.long, device=device).unsqueeze(0)
            middle  = clock(device)
            query   = torch.as_tensor(self.backbone.embeddings(episode['query']), device=device).unsqueeze(0)
            predictions = self.model(support, labels, query, n_classes).argmax(-1)[0].cpu().tolist()
        end = clock(device)
        
        return Result(predictions, middle - start, end - middle,
                      {'trainable_parameters': 0, 'context_parameters': sum(p.numel() for p in self.model.parameters()), 
                       'meta_training_seed': self.training['seed']})
   
# ================
# Stage 3 - Follow-Up 
# ================
CUES   = ('resnet', 'colour', 'coverage', 'orientation', 'frequency')
SIDE   = 128
freq   = np.fft.fftfreq(SIDE) * SIDE
RADIUS = np.rint(np.hypot(freq[:, None], freq[None, :])).astype(int).ravel()

def unit(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def describe(path):
    """Four generic descriptors, computed independently for each image."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB').resize((SIDE, SIDE), Image.Resampling.BILINEAR))

    # Four bins on each RGB axis. Square roots give smaller colour regions some weight.
    r, g, b = (rgb // 64).transpose(2, 0, 1)
    colour  = np.bincount((16 * r + 4 * g + b).ravel(), minlength=64)

    x          = rgb.astype(np.float64) / 255
    border     = np.concatenate((x[0], x[-1], x[1:-1, 0], x[1:-1, -1]))
    background = np.median(border, axis=0)
    fraction   = (np.max(np.abs(x - background), axis=2) > 0.1).mean()
    coverage   = np.array([fraction, 1 - fraction])

    grey   = x @ np.array([0.299, 0.587, 0.114])
    dy, dx = np.gradient(grey)
    angle  = np.arctan2(dy, dx) % np.pi
    bins   = np.floor(angle * 12 / np.pi).astype(int) % 12
    orientation = np.bincount(bins.ravel(), weights=np.hypot(dx, dy).ravel(), minlength=12)

    # Ignore average brightness and pool spectral energy by radial frequency.
    energy    = np.abs(np.fft.fft2(grey - grey.mean())) ** 2
    frequency = np.bincount(RADIUS, weights=energy.ravel())[1:]
    return tuple(unit(np.sqrt(v)) for v in (colour, coverage, orientation, frequency))

def simple_features(paths):
    rows = [describe(p) for p in paths]
    return {key: np.stack(col) for key, col in zip(CUES[1:], zip(*rows))}

def prototypes(x, y, n_classes):
    means = np.stack([x[y == c].mean(0) for c in range(n_classes)])
    return unit(means)

class CueAverageLearner:
    """Control using exactly the same descriptors, with uniform score averaging."""
    def __init__(self, backbone):
        self.backbone = backbone

    def run(self, episode):

        start     = clock(self.backbone.device)
        y         = np.asarray(episode['labels'])
        n_classes = len(episode['classes'])
        support   = {'resnet': self.backbone.embeddings(episode['support'])}
        support.update(simple_features(episode['support']))
        centres = {key: prototypes(x, y, n_classes) for key, x in support.items()}

        middle = clock(self.backbone.device)
        query  = {'resnet': self.backbone.embeddings(episode['query'])}
        query.update(simple_features(episode['query']))
        scores      = sum(query[k] @ centres[k].T for k in CUES) / len(CUES)
        predictions = scores.argmax(axis=1).tolist()
        end         = clock(self.backbone.device)
        return Result(predictions, middle - start, end - middle, dict(trainable_parameters=0))