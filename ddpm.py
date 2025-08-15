import torch
import torch.utils
import torch.utils.data
from tqdm.auto import tqdm
from torch import nn
import argparse
import torch.nn.functional as F
import utils
import dataset
import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import StandardScaler

class NoiseScheduler():
    """
    Noise scheduler for the DDPM model

    Args:
        num_timesteps: int, the number of timesteps
        type: str, the type of scheduler to use
        **kwargs: additional arguments for the scheduler

    This object sets up all the constants like alpha, beta, sigma, etc. required for the DDPM model
    
    """
    def __init__(self, num_timesteps=50, type="linear", **kwargs):

        self.num_timesteps = num_timesteps
        self.type = type

        if type == "linear":
            self.init_linear_schedule(**kwargs)
        elif type == "cosine":
            self.init_cosine_schedule(**kwargs)
        elif type == "sigmoid":
            self.init_sigmoid_schedule(**kwargs)
        else:
            raise NotImplementedError(f"{type} scheduler is not implemented") # change this if you implement additional schedulers


    def init_linear_schedule(self, beta_start, beta_end):
        """
        Precompute whatever quantities are required for training and sampling
        """
        self.betas = torch.linspace(beta_start, beta_end, self.num_timesteps, dtype=torch.float32)
        self.alphas = 1. - self.betas
        
    def init_cosine_schedule(self, s=0.008):
        steps = self.num_timesteps + 1
        x = torch.linspace(0, self.num_timesteps, steps)
        alphas_cumprod = torch.cos(((x / self.num_timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        self.betas = torch.clamp(betas, 0.0001, 0.9999)
        self.alphas = 1. - self.betas
    
    def init_sigmoid_schedule(self, start=-3, end=3, tau=1):
        steps = self.num_timesteps + 1
        t = torch.linspace(0, self.num_timesteps, steps)
        v_start = torch.tensor(start / tau).sigmoid()
        v_end = torch.tensor(end / tau).sigmoid()
        alpha_bars = (((-t / self.num_timesteps) * (end - start) + end) / tau).sigmoid()
        alpha_bars = (alpha_bars - v_start) / (v_end - v_start)
        betas = 1 - (alpha_bars[1:] / alpha_bars[:-1])
        self.betas = torch.clamp(betas, 0.0001, 0.9999)
        self.alphas = 1. - self.betas

    def __len__(self):
        return self.num_timesteps        
    
class DDPM(nn.Module):
    def __init__(self, n_dim=3, n_steps=200):
        """
        Noise prediction network for the DDPM

        Args:
            n_dim: int, the dimensionality of the data
            n_steps: int, the number of steps in the diffusion process
        We have separate learnable modules for `time_embed` and `model`. `time_embed` can be learned or a fixed function as well

        """
        hidden_dim=256
        super().__init__()
        self.n_dim=n_dim
        self.T=n_steps
        self.time_embed_dim=32
        self.time_embed = nn.Sequential(
            nn.Linear(1,hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim,hidden_dim),
        )
        
        self.model = nn.Sequential(
            nn.Linear(n_dim + hidden_dim, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 128),
            nn.LeakyReLU(),
            nn.Linear(128, n_dim)
        )

    def forward(self, x, t):
        """
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
            t: torch.Tensor, the timestep tensor [batch_size]

        Returns:
            torch.Tensor, the predicted noise tensor [batch_size, n_dim]
        """
        t=t.to(device)
        t=t.float()
        t_emb = self.time_embed(t).to(device)
        t_emb = t_emb.squeeze(1)
        net_input = torch.cat([x, t_emb], dim=-1)
        net_input = net_input.to(device)
        return self.model(net_input).to(device)

class ConditionalDDPM(nn.Module):
    def __init__(self, n_classes = 2, n_dim=3, n_steps=200):
        """
        Initialize the Conditional DDPM model.
        
        Args:
            n_dim: int, the dimensionality of the data
            n_steps: int, the number of steps in the diffusion process
            cond_dim: int, dimension of conditioning data (e.g., 10 for class labels)
            hidden_dim: int, hidden dimension of the network
            p_uncond: float, probability of unconditional training
        """
        super().__init__()
        self.n_dim = n_dim
        self.T = n_steps
        self.n_classes = n_classes
        hidden_dim = 256
        
        self.cond_encoder = nn.Sequential(
            nn.Linear(n_classes, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ) if n_classes > 0 else None
        
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.model = nn.Sequential(
            nn.Linear(n_dim + hidden_dim + (hidden_dim if n_classes > 0 else 0), 128),
            nn.LeakyReLU(),
            nn.Linear(128, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 512),
            nn.LeakyReLU(),
            nn.Linear(512, 128),
            nn.LeakyReLU(),
            nn.Linear(128, n_dim)
        )
    
    def forward(self, x, t, y):
        """
        Forward pass to predict noise.
        
        Args:
            x: torch.Tensor, the input data tensor [batch_size, n_dim]
            t: torch.Tensor, the timestep tensor [batch_size]
            c: torch.Tensor, conditioning information [batch_size, cond_dim]
               (can be None for unconditional generation)
        
        Returns:
            torch.Tensor, the predicted noise tensor [batch_size, n_dim]
        """
        t = t.unsqueeze(-1).float()
        t_embed = self.time_embed(t).to(device)
        cond_encoding = self.cond_encoder(y).to(device)
        net_input = torch.cat([x, t_embed, cond_encoding], dim=-1)
        net_input = net_input.to(device)
        return self.model(net_input).to(device)
    
class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

def train_classifier(dataloader, model, optimizer, epochs, device):
    """Train a classifier on the original dataset"""
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        total = 0
        
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(x)
            loss = F.cross_entropy(outputs, y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += y.size(0)
            correct += predicted.eq(y).sum().item()
        
        accuracy = 100. * correct / total
        print(f'Epoch {epoch+1}: Loss {total_loss/len(dataloader):.4f}, Accuracy: {accuracy:.2f}%')
    
    return model

def evaluate_classifier(model, test_X, test_y, device, num_classes, verbose=True, prob=False):
    """Evaluate the classifier using EMD """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        x = test_X.to(device)
        y = test_y.to(device)
        outputs = model(x)
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == y).sum().item()
        total += y.size(0)
    
    if prob:
        return outputs

    test_accuracy = 100 * correct / total
    if verbose:
        print(f"\nTest Accuracy: {test_accuracy:.2f}%")
    return test_accuracy
    
class ClassifierDDPM():
    """
    ClassifierDDPM implements a classification algorithm using the DDPM model
    """
    
    def __init__(self, model: ConditionalDDPM, noise_scheduler: NoiseScheduler):
        """
        Initialize the ClassifierDDPM.
        
        Args:
            model: ConditionalDDPM model for noise prediction
            noise_scheduler: NoiseScheduler for the diffusion process
            num_classes: int, number of classes in the dataset
        """
        num_classes = model.n_classes
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.num_classes = num_classes
        self.trials=30

    def __call__(self, x):

        return self.predict(x)

    def predict(self, x):
        """
        Predict the class label for input data
        
        Args:
            x: torch.Tensor, input data [batch_size, n_dim]
        
        Returns:
            torch.Tensor, predicted class labels [batch_size]
        """
        probabilities = self.predict_proba(x)
        return probabilities.argmax(axis=1)
        

    def predict_proba(self, x):
        """
        Predict the class probabilities for input data
        
        Args:
            x: torch.Tensor, input data [batch_size, n_dim]
        
        Returns:
            torch.Tensor, class probabilities [batch_size, num_classes]
        """
        # errors = self._compute_errors(x)
        batch_size = x.shape[0]
        n_classes = self.num_classes
        device = x.device
        all_errors = torch.zeros((batch_size, n_classes), device=device)
        
        alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
        for j in range(self.trials):
            t = torch.randint(1, self.model.T, (batch_size,), device=device)
            noisy_x, noise = forward_diffusion(x, t, alphas_cumprod, device)
            
            # x_t_batch = x_t.unsqueeze(0).expand(n_classes, -1, -1, -1)
            # t_batch = t[b].repeat(n_classes)
            
            for cls in range(n_classes):
                c = torch.zeros(batch_size, n_classes, device=device)
                c[:, cls] = 1.0
                noise_predicted = self.model(noisy_x, t, c)
                error = torch.norm(noise - noise_predicted, p=2, dim=1) ** 2
                all_errors[:, cls] += error
                
        errors = all_errors / self.trials
        probs = torch.softmax(-errors, dim=1)
        return probs
    
    def _compute_errors(self, x):
        batch_size = x.shape[0]
        n_classes = self.num_classes
        device = x.device
        all_errors = torch.zeros((batch_size, n_classes), device=device)
        
        alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
        for j in range(self.trials):
            t = torch.randint(1, self.model.T, (batch_size,), device=device)
            noisy_x, noise = forward_diffusion(x, t, alphas_cumprod, device)
            
            # x_t_batch = x_t.unsqueeze(0).expand(n_classes, -1, -1, -1)
            # t_batch = t[b].repeat(n_classes)
            
            for cls in range(n_classes):
                c = torch.zeros(batch_size, n_classes, device=device)
                c[:, cls] = 1.0
                noise_predicted = self.model(noisy_x, t, c)
                error = torch.norm(noise - noise_predicted, p=2, dim=1) ** 2
                all_errors[:, cls] += error
                
        mean_errors = all_errors / self.trials
        
        return mean_errors
    
def forward_diffusion(x0, t, alphas_cumprod, device):
    x0 = x0.to(device)
    noise = torch.randn_like(x0).to(device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod[t]).unsqueeze(-1)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod[t]).unsqueeze(-1)
    noisy_x = sqrt_alphas_cumprod * x0 + sqrt_one_minus_alphas_cumprod * noise
    return noisy_x.to(device), noise.to(device)

def train(model, noise_scheduler, dataloader, optimizer, epochs, run_name):
    """
    Train the model and save the model and necessary plots

    Args:
        model: DDPM, model to train
        noise_scheduler: NoiseScheduler, scheduler for the noise
        dataloader: torch.utils.data.DataLoader, dataloader for the dataset
        optimizer: torch.optim.Optimizer, optimizer to use
        epochs: int, number of epochs to train the model
        run_name: str, path to save the model
    """
    verbose = True
    model.train()
    losses=0
    num=0
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    for epoch in range(epochs):
        print(f'epoch number - {epoch}, is running')
        epoch_losses = []
        progress_bar = tqdm(dataloader,desc=f'Epoch {epoch+1}/{epochs}') if verbose else dataloader
            
        for x0 in progress_bar:
            x0 = x0[0]
            x0 = x0.to(device)
            t = torch.randint(0, noise_scheduler.__len__(), (x0.shape[0],), device=device)
            noisy_x, noise = forward_diffusion(x0, t, alphas_cumprod, device)
            optimizer.zero_grad()
            noise_pred = model(noisy_x, t.unsqueeze(1)).to(device)
            loss = F.mse_loss(noise_pred, noise)
            loss.backward()
            optimizer.step()
            epoch_losses.append(loss.item())
            losses = losses+loss
            num = num + 1
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {sum(epoch_losses) / len(epoch_losses)}")
    torch.save(model.state_dict(), f'{run_name}/model.pth')

def trainConditional(model, noise_scheduler, dataloader, optimizer,epochs,run_name, p_uncond, num_classes):
        """
        Perform training for the Conditional Diffusion Model over multiple epochs.
        
        Args:
            model: ConditionalDDPM, model to train
            noise_scheduler: NoiseScheduler, scheduler for the noise
            dataloader: torch.utils.data.DataLoader, the dataloader for training data
            optimizer: torch.optim.Optimizer, optimizer to use
            epochs: int, number of epochs to train the model
            run_name: str, name for saving the model state
            
        Returns:
            None
        """
        
        verbose = True
        model.to(device)
        model.train()
        losses = []
        for epoch in range(epochs):
            epoch_losses = []
            progress_bar = tqdm(dataloader,desc=f'Epoch {epoch+1}/{epochs}') if verbose else dataloader
            
            for data_batch in progress_bar:
                x, c = data_batch
                x, c = x.to(device), c.to(device)
                batch_size = x.shape[0]
            
                uncond_mask = torch.rand(batch_size, 1, device=x.device) < p_uncond
                c = torch.where(uncond_mask, torch.zeros_like(c)+num_classes, c)
                
                x = x.view(batch_size, -1).to(device)
        
                t = torch.randint(0, noise_scheduler.__len__(), (batch_size,), device=x.device)
                noisy_x, noise = forward_diffusion(x, t, noise_scheduler.alphas_cumprod, device)
                optimizer.zero_grad()
                predicted_noise = model(noisy_x, t, c)
                
                loss = F.mse_loss(predicted_noise, noise)
                epoch_losses.append(loss.item())
                
                loss.backward()
                optimizer.step()

            print(f"Epoch {epoch + 1}/{epochs}, Loss: {sum(epoch_losses) / len(epoch_losses)}")
        
        torch.save(model.state_dict(), f'{run_name}/modelCond_final_{p_uncond}.pth')
    
@torch.no_grad()
def sample(model, n_samples, noise_scheduler, return_intermediate=False): 
    """
    Sample from the model
    
    Args:
        model: DDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        return_intermediate: bool
    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]

    If `return_intermediate` is `False`,
            torch.Tensor, samples from the model [n_samples, n_dim]
    Else
        the function returns all the intermediate steps in the diffusion process as well 
        Return: [[n_samples, n_dim]] x n_steps
        Optionally implement return_intermediate=True, will aid in visualizing the intermediate steps
    """   
    model.eval()
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    intermediate=[]
    with torch.no_grad():
        x = torch.randn(n_samples, model.n_dim, device=device)
        for t in reversed(range(noise_scheduler.__len__())):
            t_tensor = torch.tensor([t], device=device).expand(n_samples)
            pred_noise = model(x, t_tensor.unsqueeze(1))
            alpha = noise_scheduler.alphas[t]
            alpha_cumprod = alphas_cumprod[t]
            beta = noise_scheduler.betas[t]
            noise = torch.randn_like(x) if t > 0 else 0
            # noise = 0
            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
            intermediate.append(x)
        if return_intermediate:
            return intermediate
        return x

@torch.no_grad()
def sample_at_t(model, x, n_samples, M, noise_scheduler, t): 
    """
    Sample from the model
    
    Args:
        model: DDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        return_intermediate: bool
    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]

    If `return_intermediate` is `False`,
            torch.Tensor, samples from the model [n_samples, n_dim]
    Else
        the function returns all the intermediate steps in the diffusion process as well 
        Return: [[n_samples, n_dim]] x n_steps
        Optionally implement return_intermediate=True, will aid in visualizing the intermediate steps
    """   
    model.eval()
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    x = x.repeat_interleave(M, dim=0)
    # print(x.shape)
    with torch.no_grad():
        t_tensor = torch.tensor([t], device=device).expand(n_samples*M)
        pred_noise = model(x, t_tensor.unsqueeze(1))
        alpha = noise_scheduler.alphas[t]
        alpha_cumprod = alphas_cumprod[t]
        beta = noise_scheduler.betas[t]
        noise = torch.randn_like(x) if t > 0 else 0
        x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
    return pred_noise

@torch.no_grad()
def sample_albatross(model, n_samples, noise_scheduler, return_intermediate=False): 
    """
    Sample from the model
    
    Args:
        model: DDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        return_intermediate: bool
    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]

    If `return_intermediate` is `False`,
            torch.Tensor, samples from the model [n_samples, n_dim]
    Else
        the function returns all the intermediate steps in the diffusion process as well 
        Return: [[n_samples, n_dim]] x n_steps
        Optionally implement return_intermediate=True, will aid in visualizing the intermediate steps
    """   
    model.eval()
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    intermediate=[]
    with torch.no_grad():
        x = torch.randn(n_samples, model.n_dim, device=device)
        for t in reversed(range(noise_scheduler.__len__())):
            t_tensor = torch.tensor([t], device=device).expand(n_samples)
            pred_noise = model(x, t_tensor.unsqueeze(1))
            alpha = noise_scheduler.alphas[t]
            alpha_cumprod = alphas_cumprod[t]
            beta = noise_scheduler.betas[t]
            noise = torch.randn_like(x) if t > 0 else 0
            # noise = 0
            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
            intermediate.append(x)
        if return_intermediate:
            return intermediate
        return x    
        
def sampleCFG(model, n_samples, noise_scheduler, guidance_scale, class_label):
    """
    Sample from the conditional model
    
    Args:
        model: ConditionalDDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        guidance_scale: float
        class_label: int

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    """
        Sample from the model using classifier-free guidance.
        
        Args:
            n_samples: int, number of samples to generate
            noise_scheduler: NoiseScheduler, scheduler for the noise
            c: torch.Tensor, conditioning information [n_samples, cond_dim]
               (can be None for unconditional generation)
            guidance_scale: float, weight for classifier-free guidance
                            (1.0 means no guidance, >1.0 increases conditioning strength)
            device: str, device to use for computation
            
        Returns:
            torch.Tensor, samples from the model [n_samples, n_dim]
        """
    
    model.eval()
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    with torch.no_grad():
        x = torch.randn(n_samples, model.n_dim, device=device)

        if class_label is not None:
            c = torch.zeros(n_samples, model.n_classes, device=device)
            c[:, class_label] = 1.0
            
            empty_c = torch.zeros_like(c)+model.n_classes
        else:
            c = None
            empty_c = None
            guidance_scale = 0.0
    
        for t in reversed(range(noise_scheduler.__len__())):
            t_sample = torch.tensor([t], device=device).expand(n_samples)
            
            pred_noise_cond = model(x, t_sample, c)
            pred_noise_uncond = model(x, t_sample, empty_c)
            pred_noise = pred_noise_cond + guidance_scale * (pred_noise_cond - pred_noise_uncond)
            alpha = noise_scheduler.alphas[t]
            alpha_cumprod = alphas_cumprod[t]
            beta = noise_scheduler.betas[t]
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
    return x

def sampleConditional(model, n_samples, noise_scheduler, class_label):
    """
    Sample from the conditional model
    
    Args:
        model: ConditionalDDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        class_label: int

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    
    model.eval()
    alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    with torch.no_grad():
        x = torch.randn(n_samples, model.n_dim, device=device)

        if class_label is not None:
            c = torch.zeros(n_samples, model.n_classes, device=device)
            c[:, class_label] = 1.0
            
            empty_c = torch.zeros_like(c)+model.n_classes
        else:
            c = None
            empty_c = None
            guidance_scale = 0.0
    
        for t in reversed(range(noise_scheduler.__len__())):
            t_sample = torch.tensor([t], device=device).expand(n_samples)
            
            pred_noise = model(x, t_sample, c)
            alpha = noise_scheduler.alphas[t]
            alpha_cumprod = alphas_cumprod[t]
            beta = noise_scheduler.betas[t]
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
    return x

# def sampleSVDD(model, n_samples, noise_scheduler, reward_scale, reward_fn):
#     """
#     Sample from the SVDD model

#     Args:
#         model: DDPM
#         n_samples: int
#         noise_scheduler: NoiseScheduler
#         reward_scale: float
#         reward_fn: callable, takes in a batch of samples torch.Tensor:[n_samples, n_dim] and returns torch.Tensor[n_samples]

#     Returns:
#         torch.Tensor, samples from the model [n_samples, n_dim]
#     """
#     device = next(model.parameters()).device
    
#     n_dim = model.n_dim
#     M=25
    
#     alphas = noise_scheduler.alphas
#     alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
    
#     # eval_interval = max(1, noise_scheduler.num_timesteps // 30)
#     x_t = torch.randn(n_samples, model.n_dim, device=device)
#     for t in reversed(range(noise_scheduler.num_timesteps)):
#         x_t = x_t.repeat_interleave(M, dim=0)
#         t_tensor = torch.tensor([t], device=device).expand(n_samples*M)
#         pred_noise = model(x_t, t_tensor.unsqueeze(1))
        
#         alpha_t = alphas[t]
#         alpha_t_bar = alphas_cumprod[t]
#         sqrt_alpha_t_bar = torch.sqrt(alpha_t_bar)
#         sqrt_one_minus_alpha_t_bar = torch.sqrt(1 - alpha_t_bar)
        
#         x0_pred = (x_t - (1-alpha_t) * pred_noise / sqrt_one_minus_alpha_t_bar.clamp(min=1e-8)) / (sqrt_alpha_t_bar.clamp(min=1e-8))
#         print(torch.norm(x_t - x0_pred, p=2))
        
#         rewards = reward_fn(x0_pred)

#         rewards_clamped = torch.clamp(rewards, -10, 10)
#         # reward_weights = torch.sigmoid(rewards * reward_scale).unsqueeze(1)
#         reward_weights = torch.exp(rewards_clamped*reward_scale).unsqueeze(1)
#         x_t = x_t.view(n_samples, M, -1)
#         pred_noise = pred_noise.view(n_samples, M, -1)
#         reward_weights = reward_weights.view(n_samples, M)
#         reward_weights = torch.softmax(reward_weights,dim=1)
#         chosen_indices = torch.multinomial(reward_weights, num_samples=1).squeeze()
#         x_t = x_t[torch.arange(n_samples), chosen_indices]
#         pred_noise = pred_noise[torch.arange(n_samples), chosen_indices]
        
#         alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
#         alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
#         posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
        
#         alpha = noise_scheduler.alphas[t]
#         alpha_cumprod = alphas_cumprod[t]
#         beta = noise_scheduler.betas[t]
#         noise = torch.randn_like(x_t)
#         x_t = (1 / torch.sqrt(alpha)) * (x_t - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
#         # print(x_t.shape)
#     return x_t
    

def sampleSVDD(model, n_samples, noise_scheduler, reward_scale, reward_fn):
    """
    Sample from the SVDD model

    Args:
        model: DDPM
        n_samples: int
        noise_scheduler: NoiseScheduler
        reward_scale: float
        reward_fn: callable, takes in a batch of samples torch.Tensor:[n_samples, n_dim] and returns torch.Tensor[n_samples]

    Returns:
        torch.Tensor, samples from the model [n_samples, n_dim]
    """
    device = next(model.parameters()).device
    
    n_dim = model.n_dim
    
    x_t = torch.randn(n_samples, n_dim, device=device)
    print(f"Initial noise contains NaN: {torch.isnan(x_t).any().item()}")
    
    alphas = noise_scheduler.alphas
    alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)
    
    eval_interval = max(1, noise_scheduler.num_timesteps // 30)
    
    reward_history = []
    sample_trajectory = []
    timesteps_evaluated = []
    
    for t in reversed(range(noise_scheduler.num_timesteps)):
        if torch.isnan(x_t).any():
            print(f"NaN detected in x_t at timestep {t}. Replacing with random noise.")
            nan_mask = torch.isnan(x_t)
            if nan_mask.all():
                x_t = torch.randn(n_samples, n_dim, device=device)
            else:
                x_t = torch.where(nan_mask, torch.randn_like(x_t), x_t)

        timesteps = torch.full((n_samples,), t, device=device, dtype=torch.long)
        timesteps = timesteps.unsqueeze(1).float()

        with torch.no_grad():
            predicted_noise = model(x_t, timesteps)
            if torch.isnan(predicted_noise).any():
                print(f"NaN detected in model output at timestep {t}")
                predicted_noise = torch.nan_to_num(predicted_noise, nan=0.0)
        
        alpha_t = alphas[t]
        alpha_t_bar = alphas_cumprod[t]
        sqrt_alpha_t_bar = torch.sqrt(alpha_t_bar)
        sqrt_one_minus_alpha_t_bar = torch.sqrt(1 - alpha_t_bar)
        
        epsilon = 1e-8
        x0_pred = (x_t - sqrt_one_minus_alpha_t_bar * predicted_noise) / (sqrt_alpha_t_bar + epsilon)
        
        if torch.isnan(x0_pred).any():
            print(f"NaN detected in x0_pred at timestep {t}")
            x0_pred = torch.nan_to_num(x0_pred, nan=0.0)
        
        if t % eval_interval == 0 or t == noise_scheduler.num_timesteps - 1:
            # try:
                with torch.no_grad():
                    rewards = reward_fn(x0_pred)

                    if torch.isnan(rewards).any():
                            print(f"NaN detected in rewards at timestep {t}")
                            rewards = torch.nan_to_num(rewards, nan=0.0)

                    reward_history.append(rewards.detach().cpu())
                    sample_trajectory.append(x0_pred.detach().cpu())
                    timesteps_evaluated.append(t)
                
                rewards_clamped = torch.clamp(rewards, -10, 10)
                reward_weights = torch.sigmoid(rewards * reward_scale).unsqueeze(1)
                # reward_weights = torch.softmax((rewards*reward_scale).unsqueeze(1),dim=0)
            # except Exception as e:
            #     print(f"Error in reward calculation at timestep {t}: {e}")
            #     reward_weights = torch.ones(n_samples, 1, device=device) * 0.5
        
        if t > 0:
            try:
                alpha_t_bar_prev = alphas_cumprod[t-1]
                sqrt_alpha_t_bar_prev = torch.sqrt(alpha_t_bar_prev)

                beta_t = 1 - alpha_t
                posterior_variance = beta_t * (1 - alpha_t_bar_prev) / (1 - alpha_t_bar)
                posterior_std = torch.sqrt(posterior_variance)
                
                coef1 = beta_t * sqrt_alpha_t_bar_prev / (1 - alpha_t_bar)
                coef2 = (1 - alpha_t_bar_prev) * torch.sqrt(alpha_t) / (1 - alpha_t_bar)
                
                # posterior_mean = (coef1 / sqrt_alpha_t_bar) * x0_pred + (coef2 / sqrt_alpha_t_bar) * x_t
                posterior_mean = coef1 * x0_pred + coef2 * x_t

                if torch.isnan(posterior_mean).any():
                    print(f"NaN detected in posterior_mean at timestep {t}")
                    posterior_mean = torch.nan_to_num(posterior_mean, nan=0.0)
                
                noise = torch.randn_like(x_t)
                
                # if 'reward_weights' in locals():
                noise_scale = torch.ones_like(reward_weights) - reward_weights
                
                x_t = posterior_mean + posterior_std * noise * noise_scale
                # else:
                #     x_t = posterior_mean + posterior_std * noise
            except Exception as e:
                print(f"Error in posterior calculation at timestep {t}: {e}")
                x_t = x_t + 0.01 * torch.randn_like(x_t)
        else:
            x_t = x0_pred
      
    if torch.isnan(x_t).any():
        print("Warning: NaNs detected in final output, replacing with zeros")
        x_t = torch.nan_to_num(x_t, nan=0.0)
        
    return x_t

def create_cfg_reward(cond_model, classifier, class_idx, guidance_scale, num_classes, noise_scheduler, device):
    def reward_fn(x0_pred):
        batch_size = x0_pred.shape[0]
        y = torch.zeros(batch_size, device=device)
        output_prob = evaluate_classifier(classifier,x0_pred,y,device,num_classes,prob=True)
        return output_prob[:,class_idx]
        # n_classes = cond_model.n_classes
        # all_errors = torch.zeros((batch_size), device=device)
        
        # alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
        
        # trials = 20
        # for j in range(trials):
        #     # t = torch.randint(1, noise_scheduler.__len__(), (batch_size,), device=device)
        #     t = torch.randint(0, noise_scheduler.__len__(), (1,), device=device).item()
        #     t = torch.full((batch_size,), t, device=device)
        #     noisy_x, noise = forward_diffusion(x0_pred, t, alphas_cumprod, device)
            
        #     # x_t_batch = x_t.unsqueeze(0).expand(n_classes, -1, -1, -1)
        #     # t_batch = t[b].repeat(n_classes)
            
        #     c = torch.zeros(batch_size, n_classes, device=device)
        #     c[:, class_idx] = 1.0
        #     noise_predicted = cond_model(noisy_x, t, c)
        #     error = torch.norm(noise - noise_predicted, p=2, dim=1) ** 2
        #     all_errors += error
                
        # mean_errors = all_errors / trials
        # all_probs = torch.softmax(-mean_errors, dim=0)
        # return all_probs
        # cond = F.one_hot(torch.tensor([class_idx] * batch_size, device=device), 
        #                 num_classes=num_classes).float()
        
        # # t = torch.randint(0, noise_scheduler.__len__(), (1,), device=device).item()
        # t=noise_scheduler.__len__()-1
        # t = torch.full((batch_size,), t, device=device)
        # noisy_x, noise = forward_diffusion(x0_pred, t, noise_scheduler.alphas_cumprod, device)
        # c = torch.zeros(batch_size, cond_model.n_classes, device=device)
        # c[:, class_idx] = 1.0
        # empty_c = torch.zeros_like(c)+cond_model.n_classes
        # x = noisy_x
        # alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)
        # alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        # posterior_variance = noise_scheduler.betas.to(device) * (1. - alphas_cumprod_prev.to(device)) / (1. - alphas_cumprod.to(device))
    
        # with torch.no_grad():
        #     for t_curr in reversed(range(noise_scheduler.__len__())):
        #         t_sample = torch.tensor([t_curr], device=device).expand(batch_size)
        #         pred_noise_cond = cond_model(x, t_sample, c)
        #         pred_noise_uncond = cond_model(x, t_sample, empty_c)
        #         pred_noise = pred_noise_cond + guidance_scale * (pred_noise_cond - pred_noise_uncond)
        #         alpha = noise_scheduler.alphas[t].to(device)
        #         alpha_cumprod = alphas_cumprod[t].to(device)
        #         beta = noise_scheduler.betas[t].to(device)
        #         noise = torch.randn_like(x)
        #         val = (beta / torch.sqrt(1 - alpha_cumprod)).unsqueeze(1)
        #         x = (1 / torch.sqrt(alpha)).unsqueeze(1) * (x - val * pred_noise) + torch.sqrt(posterior_variance[t]).unsqueeze(1) * noise
        # l2_distances = torch.norm(x0_pred - x, dim=1)
        # probabilities = torch.softmax(-l2_distances, dim=0)
        # return probabilities
    return reward_fn

def compare_classifier_vs_reward(test_samples, test_labels, classifier, reward_fn, class_idx, device):
    """
    Compare the accuracy of a classifier vs a reward function on the same test set.
    
    Args:
        test_samples: Tensor of test samples
        test_labels: Tensor of true labels (0/1 for binary case)
        classifier: Trained classifier model
        reward_fn: Reward function created with create_cfg_reward
        class_idx: Target class index
        device: Device to run computations on
    
    Returns:
        Dictionary with accuracy metrics and score arrays
    """
    classifier.eval()
    
    test_samples = test_samples.to(device)
    test_labels = test_labels.to(device)
    
    binary_labels = (test_labels == class_idx).float()
    
    with torch.no_grad():
        classifier_outputs = classifier(test_samples)
        classifier_probs = torch.softmax(classifier_outputs, dim=1)
        classifier_scores = classifier_probs[:, class_idx]
    
    with torch.no_grad():
        reward_scores = reward_fn(test_samples)
    
    binary_labels_np = binary_labels.cpu().numpy()
    classifier_scores_np = classifier_scores.cpu().numpy()
    reward_scores_np = reward_scores.cpu().numpy()
    
    scaler = StandardScaler()
    normalized_reward_scores = scaler.fit_transform(reward_scores_np.reshape(-1, 1)).flatten()
    
    c_fpr, c_tpr, c_thresholds = roc_curve(binary_labels_np, classifier_scores_np)
    r_fpr, r_tpr, r_thresholds = roc_curve(binary_labels_np, normalized_reward_scores)
    
    c_auc = auc(c_fpr, c_tpr)
    r_auc = auc(r_fpr, r_tpr)
    
    c_optimal_idx = np.argmax(c_tpr - c_fpr)
    r_optimal_idx = np.argmax(r_tpr - r_fpr)
    
    c_optimal_threshold = c_thresholds[c_optimal_idx]
    r_optimal_threshold = r_thresholds[r_optimal_idx]
    
    c_predictions = (classifier_scores_np >= c_optimal_threshold).astype(int)
    r_predictions = (normalized_reward_scores >= r_optimal_threshold).astype(int)
    
    c_accuracy = accuracy_score(binary_labels_np, c_predictions)
    r_accuracy = accuracy_score(binary_labels_np, r_predictions)
    
    c_precision, c_recall, _ = precision_recall_curve(binary_labels_np, classifier_scores_np)
    r_precision, r_recall, _ = precision_recall_curve(binary_labels_np, normalized_reward_scores)
    
    correlation = np.corrcoef(classifier_scores_np, normalized_reward_scores)[0, 1]
    
    return {
        'c_accuracy': c_accuracy,
        'r_accuracy': r_accuracy,
        'c_auc': c_auc,
        'r_auc': r_auc,
        'c_fpr': c_fpr,
        'c_tpr': c_tpr,
        'r_fpr': r_fpr,
        'r_tpr': r_tpr,
        'c_precision': c_precision,
        'c_recall': c_recall,
        'r_precision': r_precision,
        'r_recall': r_recall,
        'correlation': correlation,
        'classifier_scores': classifier_scores_np,
        'reward_scores': normalized_reward_scores,
        'labels': binary_labels_np
    }

def plot_comparison_results(results):
    """
    Create comprehensive plots comparing classifier and reward function performance.
    
    Args:
        results: Dictionary returned by compare_classifier_vs_reward
    """
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    
    axs[0, 0].plot(results['c_fpr'], results['c_tpr'], label=f'Classifier (AUC = {results["c_auc"]:.3f})')
    axs[0, 0].plot(results['r_fpr'], results['r_tpr'], label=f'Reward Function (AUC = {results["r_auc"]:.3f})')
    axs[0, 0].plot([0, 1], [0, 1], 'k--')
    axs[0, 0].set_xlabel('False Positive Rate')
    axs[0, 0].set_ylabel('True Positive Rate')
    axs[0, 0].set_title('ROC Curves')
    axs[0, 0].legend()
    axs[0, 0].grid(True, alpha=0.3)
    
    axs[0, 1].plot(results['c_recall'], results['c_precision'], label='Classifier')
    axs[0, 1].plot(results['r_recall'], results['r_precision'], label='Reward Function')
    axs[0, 1].set_xlabel('Recall')
    axs[0, 1].set_ylabel('Precision')
    axs[0, 1].set_title('Precision-Recall Curves')
    axs[0, 1].legend()
    axs[0, 1].grid(True, alpha=0.3)
    
    axs[1, 0].hist(results['classifier_scores'][results['labels']==1], alpha=0.5, bins=20, label='Positive Class')
    axs[1, 0].hist(results['classifier_scores'][results['labels']==0], alpha=0.5, bins=20, label='Negative Class')
    axs[1, 0].set_xlabel('Classifier Score')
    axs[1, 0].set_ylabel('Count')
    axs[1, 0].set_title('Classifier Score Distribution')
    axs[1, 0].legend()
    axs[1, 0].grid(True, alpha=0.3)
    
    axs[1, 1].hist(results['reward_scores'][results['labels']==1], alpha=0.5, bins=20, label='Positive Class')
    axs[1, 1].hist(results['reward_scores'][results['labels']==0], alpha=0.5, bins=20, label='Negative Class')
    axs[1, 1].set_xlabel('Normalized Reward Score')
    axs[1, 1].set_ylabel('Count')
    axs[1, 1].set_title('Reward Score Distribution')
    axs[1, 1].legend()
    axs[1, 1].grid(True, alpha=0.3)
    
    plt.figtext(0.5, 0.01, f"Classifier Accuracy: {results['c_accuracy']:.3f} | Reward Function Accuracy: {results['r_accuracy']:.3f} | Correlation: {results['correlation']:.3f}", 
                ha='center', fontsize=12, bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.suptitle('Classifier vs Reward Function Performance Comparison', fontsize=16)
    
    return fig
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=['train', 'sample','train_conditional', 'sample_conditional', 'train_guided', 'sample_guided', 'train_classifier','sample_svdd_cfg','compare_train_classifier_SVDD'], default='sample')
    parser.add_argument("--n_steps", type=int, default=None)
    parser.add_argument("--lbeta", type=float, default=None)
    parser.add_argument("--ubeta", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dataset", type=str, default = None)
    parser.add_argument("--seed", type=int, default = 42)
    parser.add_argument("--n_dim", type=int, default = None)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--p_uncond", type=float, default=0.1)
    parser.add_argument("--guidance_scales", type=str, default="1.0,2.0,5.0,10.0,20.0")
    parser.add_argument("--classifier_epochs", type=int, default=10)
    parser.add_argument("--test_split", type=float, default=0.1)
    parser.add_argument("--scheduling", type=str, default="linear")
    parser.add_argument("--s_cosine", type=float, default=0.008)
    parser.add_argument("--start_sigmoid", type=float, default=-3)
    parser.add_argument("--end_sigmoid", type=float, default=3)

    args = parser.parse_args()
    utils.seed_everything(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_X, data_y = dataset.load_dataset(args.dataset)
    data_X = data_X.to(device)

    num_classes = len(np.unique(data_y)) if data_y is not None else 1
    cond_dim = num_classes
    
    if(args.scheduling == "cosine"):
        noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, type="cosine", s=args.s_cosine)
        print("coisne")
    elif(args.scheduling == "sigmoid"):
        noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, type="sigmoid", start=args.start_sigmoid, end=args.end_sigmoid)
    else:
        noise_scheduler = NoiseScheduler(num_timesteps=args.n_steps, beta_start=args.lbeta, beta_end=args.ubeta)
    noise_scheduler.alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)

    if args.mode == 'train':
        data_y = torch.randn(data_X.shape[0], 1)
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}_{args.scheduling}'
        os.makedirs(run_name, exist_ok=True)

        model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps)
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        epochs = args.epochs
        dataloader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(train_X), batch_size=args.batch_size, shuffle=True)
        print(f"Training standard DDPM model with {args.n_dim} dimensions...")
        train(model, noise_scheduler, dataloader, optimizer, epochs, run_name)
        print(f"Model saved to {run_name}/model.pth")

    elif args.mode == 'sample':
        data_y = torch.randn(data_X.shape[0], 1)
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}_{args.scheduling}'
        
        model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps)
        model = model.to(device)
        model.load_state_dict(torch.load(f'{run_name}/model.pth'))
        

        print(f"Sampling from standard DDPM model...")
        samples = sample(model, args.n_samples, noise_scheduler)
        torch.save(samples, f'{run_name}/samples_{args.seed}_{args.n_samples}.pth')
        print(f"Samples saved to {run_name}/samples_{args.seed}_{args.n_samples}.pth")
        print(samples.shape)

        subsample_test_X = utils.sample(test_X, size = args.n_samples)
        print(subsample_test_X.shape)
        subsample_train_X = utils.sample(train_X, size = args.n_samples)
        print(subsample_train_X.shape)
        print(f'number of time steps - {args.n_steps}')
        print(f'EMD value - {utils.get_emd(subsample_test_X.cpu().numpy(), samples.cpu().numpy())}')
        print(f'EMD value - {utils.get_emd(subsample_train_X.cpu().numpy(), samples.cpu().numpy())}')
        print(f'EMD value - {utils.get_emd(subsample_test_X.cpu().numpy(), subsample_train_X.cpu().numpy())}')
        print(f'NLL value - {utils.get_nll(subsample_test_X.cpu(), samples.cpu()):.3f}')
        print(f'NLL value - {utils.get_nll(subsample_train_X.cpu(), samples.cpu()):.3f}')
        print(f'NLL value - {utils.get_nll(subsample_train_X.cpu(), subsample_test_X.cpu()):.3f}')
        
        if(args.dataset != "albatross"):
            samples = sample(model, 8000, noise_scheduler)
            fig = plt.figure()
            ax = fig.add_subplot(1, 1,1)
            ax.scatter(samples[:, 0].cpu(), samples[:, 1].cpu(), cmap='viridis')
            plt.savefig(f'./images/{args.dataset}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.scheduling}.png')
    
    elif args.mode == 'train_guided' or args.mode == 'train_conditional':
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
        os.makedirs(run_name, exist_ok=True)
        
        model = ConditionalDDPM(
            n_classes=num_classes,
            n_dim=args.n_dim,
            n_steps=args.n_steps
        )
        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_X, F.one_hot(train_y, num_classes).float()), 
            batch_size=args.batch_size, 
            shuffle=True
        )
        
        print(f"Training conditional DDPM model with {args.n_dim} dimensions and {num_classes} classes...")
        trainConditional(model, noise_scheduler, dataloader, optimizer, args.epochs, run_name, p_uncond=args.p_uncond, num_classes=num_classes)
        print(f"Model saved to {run_name}/modelCond_final_{args.p_uncond}.pth")
    elif args.mode == 'sample_conditional':
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
            
        model = ConditionalDDPM(
            n_classes=num_classes,
            n_dim=args.n_dim,
            n_steps=args.n_steps
        )
        model = model.to(device)
        model.load_state_dict(torch.load(f'{run_name}/modelCond_final_{args.p_uncond}.pth'))
        
        samples_per_class = args.n_samples // num_classes
        leftover_samples = args.n_samples % num_classes
        all_samples=[]
        for class_idx in range(num_classes):
            print(f"Sampling class {class_idx}...")
            class_samples = sampleConditional(
                model, 
                samples_per_class + (1 if class_idx < leftover_samples else 0), 
                noise_scheduler,
                class_idx
            )
            all_samples.append(class_samples)
        indexed_samples = [torch.cat((sample, torch.full((sample.shape[0], 1), i, device=sample.device)), dim=1) for i, sample in enumerate(all_samples)]
        samples = torch.cat(indexed_samples, dim=0)
        fig = plt.figure()
        ax = fig.add_subplot(1,1,1)
        ax.scatter(samples[:, 0].cpu().detach().numpy(), samples[:, 1].cpu().detach().numpy(), c = samples[:,2].cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("moons")
        plt.savefig(f'./images/Cond_{args.dataset}_{args.n_steps}_{args.scheduling}_conditional.png')
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        train_y = train_y.view(-1, 1)
        test_y = test_y.view(-1, 1)
        train_X = torch.cat((train_X.to(device), train_y.to(device)),dim=1)
        test_X = torch.cat((test_X.to(device), test_y.to(device)),dim=1)
        
        print(f"NLL of samples w.r.t train split: {utils.get_nll(train_X.cpu(), samples.cpu()):.3f}")
        print(f"NLL of samples w.r.t test  split {utils.get_nll(test_X.cpu(), samples.cpu()):.3f}")
        print(f"NLL of Test Data w.r.t train split: {utils.get_nll(train_X.cpu(), test_X.cpu()):.3f}")
        subsample_size = 300
        if(args.dataset == "manycircles" or args.dataset == "blobs"):
            test_X = train_X.clone()
            test_y = train_y.clone()
        for i, sample in enumerate(all_samples):
            indices = (train_y == i).nonzero(as_tuple=True)[0]
            class_data_train = train_X[indices,0:2]
            
            indices = (test_y == i).nonzero(as_tuple=True)[0]
            class_data_test = test_X[indices,0:2]
            
            subsample_test_X = utils.sample(class_data_test, size = subsample_size)
            subsample_train_X = utils.sample(class_data_train, size = subsample_size)
            subsample_samples = utils.sample(sample, size = subsample_size)
            
            print(f"NLL of samples w.r.t train split for class{i}: {utils.get_nll(subsample_train_X.cpu(), subsample_samples.cpu()):.3f}")
            print(f"NLL of samples w.r.t test  split for class{i}: {utils.get_nll(subsample_test_X.cpu(), subsample_samples.cpu()):.3f}")
            print(f"NLL of Test Data w.r.t train split for class{i}: {utils.get_nll(subsample_train_X.cpu(), subsample_test_X.cpu()):.3f}")
            
            test_emd =  utils.get_emd(subsample_test_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
            train_emd = utils.get_emd(subsample_train_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
            
            print(f'EMD w.r.t test split for class {i} : {test_emd: .3f}')
            print(f'EMD w.r.t train split for class {i} : {train_emd: .3f}')
        
    elif args.mode == 'sample_guided':
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        
        classifier = SimpleClassifier(train_X.shape[1], 128, num_classes).to(device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
        
        train_dataset = torch.utils.data.TensorDataset(train_X, train_y)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
        
        print("Training classifier...")
        classifier = train_classifier(train_dataloader, classifier, optimizer, 30, device)
        evaluate_classifier(classifier, test_X, test_y, device, num_classes)
        guidance_range = [0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
        
        guidance_level_acc=[]
        for guidance_scale in guidance_range:
            run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
            
            model = ConditionalDDPM(
                n_classes=num_classes,
                n_dim=args.n_dim,
                n_steps=args.n_steps
            )
            model = model.to(device)
            model.load_state_dict(torch.load(f'{run_name}/modelCond_final_{args.p_uncond}.pth'))
            
            print(f"Sampling from all {num_classes} classes with guidance scale {guidance_scale}...")
            all_samples = []
            sample_accuracy=[]
            samples_per_class = args.n_samples // num_classes
            leftover_samples = args.n_samples % num_classes
            for class_idx in range(num_classes):
                print(f"Sampling class {class_idx}...")
                class_samples = sampleCFG(
                    model, 
                    samples_per_class + (1 if class_idx < leftover_samples else 0), 
                    noise_scheduler,
                    guidance_scale,
                    class_idx
                )
                all_samples.append(class_samples)
                sample_accuracy.append(evaluate_classifier(classifier, class_samples, torch.full((class_samples.shape[0], 1), class_idx, device=device).squeeze(1),device,class_idx, False))
            guidance_level_acc.append(sample_accuracy)
            indexed_samples = [torch.cat((sample, torch.full((sample.shape[0], 1), i, device=sample.device)), dim=1) for i, sample in enumerate(all_samples)]
            samples = torch.cat(indexed_samples, dim=0)
            fig = plt.figure()
            ax = fig.add_subplot(1,1,1)
            ax.scatter(samples[:, 0].cpu().detach().numpy(), samples[:, 1].cpu().detach().numpy(), c = samples[:,2].cpu().detach().numpy(), cmap='viridis', s = 5)
            ax.set_title("moons")
            plt.savefig(f'./images/Cond_{args.dataset}_{args.n_steps}_{args.scheduling}_{guidance_scale}.png')

            data_X, data_y = dataset.load_dataset(args.dataset)
            data_X = data_X.to(device)
            data_y = data_y.to(device)
            train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
            train_y = train_y.view(-1, 1)
            test_y = test_y.view(-1, 1)
            train_X = torch.cat((train_X, train_y),dim=1)
            test_X = torch.cat((test_X, test_y),dim=1)
            
            print(f"NLL of samples w.r.t train split: {utils.get_nll(train_X.cpu(), samples.cpu()):.3f}")
            print(f"NLL of samples w.r.t test  split {utils.get_nll(test_X.cpu(), samples.cpu()):.3f}")
            print(f"NLL of Test Data w.r.t train split: {utils.get_nll(train_X.cpu(), test_X.cpu()):.3f}")
            subsample_size = 300
            if(args.dataset == "manycircles" or args.dataset == "blobs"):
                test_X = train_X.clone()
                test_y = train_y.clone()
                print(test_X.shape)
            for i, sample in enumerate(all_samples):
                indices = (train_y == i).nonzero(as_tuple=True)[0]
                class_data_train = train_X[indices,0:2]
                print(class_data_train.shape)
                
                indices = (test_y == i).nonzero(as_tuple=True)[0]
                class_data_test = test_X[indices,0:2]
                print(class_data_test.shape)
                
                subsample_test_X = utils.sample(class_data_test, size = subsample_size)
                print(subsample_test_X.shape)
                subsample_train_X = utils.sample(class_data_train, size = subsample_size)
                subsample_samples = utils.sample(sample, size = subsample_size)
                
                print(f"NLL of samples w.r.t train split for class {i}: {utils.get_nll(subsample_train_X.cpu(), subsample_samples.cpu()):.3f}")
                print(f"NLL of samples w.r.t test  split for class {i}: {utils.get_nll(subsample_test_X.cpu(), subsample_samples.cpu()):.3f}")
                print(f"NLL of Test Data w.r.t train split for class {i}: {utils.get_nll(subsample_train_X.cpu(), subsample_test_X.cpu()):.3f}")
                
                test_emd =  utils.get_emd(subsample_test_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
                train_emd = utils.get_emd(subsample_train_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
                
                print(f'EMD w.r.t test split for class {i} : {test_emd: .3f}')
                print(f'EMD w.r.t train split for class {i} : {train_emd: .3f}')

            
            train_emd_list = []
            test_emd_list = []
            
            subsample_test_X = utils.sample(test_X, size = subsample_size)
            subsample_train_X = utils.sample(train_X, size = subsample_size)
            test_emd =  utils.get_emd(subsample_train_X.detach().cpu().numpy(), subsample_test_X.detach().cpu().numpy())
            print(f"emd with train and test data : {test_emd}")
            
            for i in range(1):
                subsample_test_X = utils.sample(test_X, size = subsample_size)
                subsample_train_X = utils.sample(train_X, size = subsample_size)
                subsample_samples = utils.sample(samples, size = subsample_size)
                print(f"train_X type: {type(train_X)}, shape: {train_X.shape if isinstance(train_X, torch.Tensor) else np.shape(train_X)}")
                print(f"samples type: {type(samples)}, shape: {samples.shape if isinstance(samples, torch.Tensor) else np.shape(samples)}")
                print(f"subsample_samples type: {type(subsample_samples)}, shape: {subsample_samples.shape if isinstance(subsample_samples, torch.Tensor) else np.shape(subsample_samples)}")
                test_emd =  utils.get_emd(subsample_test_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
                train_emd = utils.get_emd(subsample_train_X.detach().cpu().numpy(), subsample_samples.detach().cpu().numpy())
                print(f'{i} EMD w.r.t test split : {test_emd: .3f}')
                print(f'{i} EMD w.r.t train split: {train_emd: .3f}')
                train_emd_list.append(train_emd)
                test_emd_list.append(test_emd)

            print(f" ---------------------------------")
            print(f"Average EMD w.r.t test split : {np.mean(test_emd_list):.3f} ± {np.std(test_emd_list):.3f}")
            print(f"Average EMD w.r.t train split: {np.mean(train_emd_list):.3f} ± {np.std(train_emd_list):.3f}")
            
            subsample_test_X = utils.sample(test_X, size = subsample_size)
            subsample_train_X = utils.sample(train_X, size = subsample_size)
            test_emd =  utils.get_emd(subsample_train_X.detach().cpu().numpy(), subsample_test_X.detach().cpu().numpy())
            print(f"emd with train and test data : {test_emd}")
        
        print(guidance_level_acc)
        guidance_level_acc = np.array(guidance_level_acc)
        num_instances, num_classes = guidance_level_acc.shape
        plt.figure(figsize=(8, 5))
        for class_idx in range(num_classes):
            plt.plot(guidance_range, guidance_level_acc[:,class_idx], alpha=0.5, label=f'Class {class_idx}', marker='x')
        plt.xlabel("guidance value")
        plt.ylabel("accuracy")
        plt.title("guidance value vs accuracy")
        plt.legend()
        plt.savefig(f'./images/Cond_{args.dataset}_{args.n_steps}_{args.scheduling}_grpah.png')

    elif args.mode == 'train_classifier':
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        train_X = train_X.to(device)
        train_y = train_y.to(device)
        test_X = test_X.to(device)
        test_y = test_y.to(device)
        run_name = f'exps/classifier_{args.dataset}'
        os.makedirs(run_name, exist_ok=True)
        
        classifier = SimpleClassifier(
            input_dim=args.n_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes
        ).to(device)
        
        optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
        
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(train_X, train_y), 
            batch_size=args.batch_size, 
            shuffle=True
        )
        
        print(f"Training classifier for {args.dataset} dataset...")
        train_classifier(dataloader, classifier, optimizer, args.epochs, device)
        
        print("Initializing ClassifierDDPM...")
        cond_ddpm_run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
        conditional_model = ConditionalDDPM(
                n_classes=num_classes,
                n_dim=args.n_dim,
                n_steps=args.n_steps
        ).to(device)
        
        try:
            conditional_model.load_state_dict(torch.load(f'{cond_ddpm_run_name}/modelCond_final.pth'))
            print("Loaded pre-trained conditional DDPM model")
        except FileNotFoundError:
            print("Pre-trained conditional DDPM model not found. Please train it first using --mode train_conditional")
        
        
        fig = plt.figure(figsize=(12, 5))
        
        ax = fig.add_subplot(1,3,1)
        ax.scatter(test_X[:, 0].cpu().detach().numpy(), test_X[:, 1].cpu().detach().numpy(), c = test_y.cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("Original")
        
        classifier.eval()     
        with torch.no_grad():
            x = test_X.to(device)
            outputs = classifier(x)
            _, predicted_classifier = torch.max(outputs, 1)
        
        ax = fig.add_subplot(1,3,2)
        ax.scatter(test_X[:, 0].cpu().detach().numpy(), test_X[:, 1].cpu().detach().numpy(), c = predicted_classifier.cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("trained_classifier")
        
        classifier_ddpm = ClassifierDDPM(conditional_model, noise_scheduler)
        predicted_DDPM = classifier_ddpm.__call__(test_X)
        ax = fig.add_subplot(1,3,3)
        ax.scatter(test_X[:, 0].cpu().detach().numpy(), test_X[:, 1].cpu().detach().numpy(), c = predicted_DDPM.cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("classifierDDPM")
        plt.savefig(f'./images/Cond_{args.dataset}_{args.n_steps}_{args.scheduling}_classifierDDPM.png')
        
        correct = (predicted_DDPM == test_y).sum().item()
        total = test_y.size(0)
        test_accuracy = 100 * correct / total
        print(f'Accuracy of the classifierDDPM is {test_accuracy}')
    elif args.mode == 'sample_svdd_cfg':
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)
        cond_run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
        uncond_run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
        
        cond_model = ConditionalDDPM(
            n_classes = num_classes,
            n_dim=args.n_dim, 
            n_steps=args.n_steps,
        ).to(device)
        cond_model.load_state_dict(torch.load(f'{cond_run_name}/modelCond_final.pth'))
        cond_model.eval()
        
        uncond_model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps).to(device)
        uncond_model.load_state_dict(torch.load(f'{uncond_run_name}/model.pth'))
        uncond_model.eval()
    
        print(f"Sampling from all {num_classes} classes with SVDD using CFG reward...")
        all_samples = []
        samples_per_class = args.n_samples // num_classes
        leftover_samples = args.n_samples % num_classes
        
        
        classifier = SimpleClassifier(
            input_dim=args.n_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes
        ).to(device)
        
        optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
        
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(data_X, data_y), 
            batch_size=args.batch_size,
            shuffle=True
        )
        
        print(f"Training classifier for {args.dataset} dataset...")
        train_classifier(dataloader, classifier, optimizer, args.epochs, device)
        
        for class_idx in range(num_classes):
            print(f"Sampling class {class_idx} with guidance scale {args.guidance_scale}...")
            cfg_reward = create_cfg_reward(cond_model,classifier,class_idx, args.guidance_scale,num_classes,noise_scheduler, device)
            
            class_samples = sampleSVDD(
                model=uncond_model,
                n_samples=samples_per_class + (1 if class_idx < leftover_samples else 0),
                noise_scheduler=noise_scheduler,
                reward_scale=50.0,
                reward_fn=cfg_reward
            )
            all_samples.append(class_samples)
            print(class_samples.shape)
            fig = plt.figure()
            ax = fig.add_subplot(1, 1,1)
            ax.scatter(class_samples[:, 0].cpu().detach().numpy(), class_samples[:, 1].cpu().detach().numpy(), cmap='viridis')
            plt.savefig(f'./images/{args.dataset}_{args.n_steps}_SVDD_{class_idx}.png')
        
        indexed_samples = [torch.cat((sample, torch.full((sample.shape[0], 1), i, device=sample.device)), dim=1) for i, sample in enumerate(all_samples)]
        samples = torch.cat(indexed_samples, dim=0)
        fig = plt.figure()
        ax = fig.add_subplot(1,1,1)
        ax.scatter(samples[:, 0].cpu().detach().numpy(), samples[:, 1].cpu().detach().numpy(), c = samples[:,2].cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("moons")
        plt.savefig(f'./images/{args.dataset}_{args.n_steps}_SVDD_{class_idx}_full.png')
        
        samples = torch.cat(all_samples, dim=0)
    
        torch.save(samples, f'{uncond_run_name}/svdd_cfg_samples_{args.seed}_{args.guidance_scale}_{args.n_samples}.pth')
        print(f"Samples saved to {uncond_run_name}/svdd_cfg_samples_{args.seed}_{args.guidance_scale}_{args.n_samples}.pth")

        print(f"NLL of samples w.r.t train split: {utils.get_nll(train_X.cpu(), samples.cpu()):.3f}")
        print(f"NLL of samples w.r.t test split: {utils.get_nll(test_X.cpu(), samples.cpu()):.3f}")
        print(f"NLL of Test Data w.r.t train split: {utils.get_nll(train_X.cpu(), test_X.cpu()):.3f}")

        print("Debugging NLL calculation...")
        print(f"Samples shape: {samples.shape}, range: [{samples.min().item():.4f}, {samples.max().item():.4f}]")
        print(f"Samples contain NaN: {torch.isnan(samples).any().item()}")

        print(f"Train_X shape: {train_X.shape}, range: [{train_X.min().item():.4f}, {train_X.max().item():.4f}]")
        print(f"Train_X contains NaN: {torch.isnan(train_X).any().item()}")

        try:
            train_nll = utils.get_nll(train_X.cpu(), samples.cpu())
            print(f"NLL of samples w.r.t train split: {train_nll:.3f}")
        except Exception as e:
            print(f"Error calculating train NLL: {e}")

        try:
            test_nll = utils.get_nll(test_X.cpu(), samples.cpu())
            print(f"NLL of samples w.r.t test split: {test_nll:.3f}")
        except Exception as e:
            print(f"Error calculating test NLL: {e}")

        subsample_size = min(args.n_samples, len(test_X), len(train_X))
        train_emd_list = []
        test_emd_list = []
        test_train_emd_list = []
        
        for i in range(1):
            subsample_test_X = utils.sample(test_X, size=subsample_size)
            subsample_train_X = utils.sample(train_X, size=subsample_size)
            subsample_samples = utils.sample(samples, size=subsample_size)
            
            test_emd = utils.get_emd(subsample_test_X.detach().cpu().numpy(), 
                                    subsample_samples.detach().cpu().numpy())
            train_emd = utils.get_emd(subsample_train_X.detach().cpu().numpy(), 
                                    subsample_samples.detach().cpu().numpy())
            test_train_emd = utils.get_emd(subsample_train_X.detach().cpu().numpy(), 
                                    subsample_test_X.detach().cpu().numpy())
            
            print(f'{i} EMD w.r.t test split: {test_emd:.3f}')
            print(f'{i} EMD w.r.t train split: {train_emd:.3f}')
            print(f'{i} EMD between train and test split: {test_train_emd:.3f}')
            
            train_emd_list.append(train_emd)
            test_emd_list.append(test_emd)
            test_train_emd_list.append(test_train_emd)
        
        print(f" ---------------------------------")
        print(f"Average EMD w.r.t test split: {np.mean(test_emd_list):.3f} ± {np.std(test_emd_list):.3f}")
        print(f"Average EMD w.r.t train split: {np.mean(train_emd_list):.3f} ± {np.std(train_emd_list):.3f}")
        print(f"Average EMD between train and test split: {np.mean(test_train_emd_list):.3f} ± {np.std(test_train_emd_list):.3f}")
        
        classifier = SimpleClassifier(
            input_dim=args.n_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes
        ).to(device)
        
        optimizer = torch.optim.Adam(classifier.parameters(), lr=args.lr)
        
        dataloader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(data_X, data_y), 
            batch_size=args.batch_size, 
            shuffle=True
        )
        
        train_classifier(dataloader, classifier, optimizer, args.epochs, device)
        
        classifier.eval()  
        total=0 
        correct=0  
        samples = torch.cat(indexed_samples, dim=0)
        with torch.no_grad():
            outputs = classifier(samples[:,0:2])
            _, predicted_classifier = torch.max(outputs, 1)
            total += predicted_classifier.size(0)
            correct += samples[:,2].eq(predicted_classifier).sum().item()
        accuracy = 100. * correct / total
        print(f'Accuracy of the SVDD sample : {accuracy}%')
        
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(1,2,1)
        ax.scatter(samples[:, 0].cpu().detach().numpy(), samples[:, 1].cpu().detach().numpy(), c = predicted_classifier.cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("trained_classifier")
        
        samples = torch.cat(indexed_samples, dim=0)
        ax = fig.add_subplot(1,2,2)
        ax.scatter(samples[:, 0].cpu().detach().numpy(), samples[:, 1].cpu().detach().numpy(), c = samples[:,2].cpu().detach().numpy(), cmap='viridis', s = 5)
        ax.set_title("SVDD")
        plt.savefig(f'./images/{args.dataset}_{args.n_steps}_SVDD_combined_full.png')

    elif args.mode == 'compare_train_classifier_SVDD':        
        train_X, train_y, test_X, test_y = utils.split_data(data_X, data_y, 0.9)

        cond_run_name = f'exps/cond_ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}'
        uncond_run_name = f'exps/ddpm_{args.n_dim}_{args.n_steps}_{args.lbeta}_{args.ubeta}_{args.dataset}_{args.scheduling}'
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        class_idx = 1
        guidance_scale = 1.0

        cond_model = ConditionalDDPM(
            n_classes = num_classes,
            n_dim=args.n_dim, 
            n_steps=args.n_steps,
        ).to(device)
        cond_model.load_state_dict(torch.load(f'{cond_run_name}/modelCond_final.pth'))
        cond_model.eval()
        
        uncond_model = DDPM(n_dim=args.n_dim, n_steps=args.n_steps).to(device)
        uncond_model.load_state_dict(torch.load(f'{uncond_run_name}/model.pth'))
        uncond_model.eval()
        
        test_samples, test_labels = test_X, test_y
        
        classifier = SimpleClassifier(train_X.shape[1], 128, num_classes).to(device)
        optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
        
        train_dataset = torch.utils.data.TensorDataset(train_X, train_y)
        train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
        
        print("Training classifier...")
        classifier = train_classifier(train_dataloader, classifier, optimizer, 30, device)
        
        reward_fn = create_cfg_reward(cond_model,uncond_model,class_idx, guidance_scale,num_classes,device)
        
        results = compare_classifier_vs_reward(test_samples, test_labels, 
                                            classifier, reward_fn, 
                                            class_idx, device)
        fig = plot_comparison_results(results)
        plt.savefig('./images/classifier_vs_reward_comparison.png', dpi=300)
        print(f"Plot saved as 'classifier_vs_reward_comparison.png'")
        print(f"Classifier Accuracy: {results['c_accuracy']:.3f}")
        print(f"Reward Function Accuracy: {results['r_accuracy']:.3f}")
        print(f"Correlation: {results['correlation']:.3f}")
    else:
        raise ValueError(f"Invalid mode {args.mode}")