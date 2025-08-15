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
#from tqdm import tqdm
import numpy as np
import json
import seaborn as sns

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
    def __init__(self, n_dim=3, n_steps=200, hidden_dim=256):
        """
        Noise prediction network for the DDPM

        Args:
            n_dim: int, the dimensionality of the data
            n_steps: int, the number of steps in the diffusion process
        We have separate learnable modules for `time_embed` and `model`. `time_embed` can be learned or a fixed function as well

        """
        super().__init__()
        self.n_dim=n_dim
        self.T=n_steps
        self.time_embed_dim=32
        self.time_embed = nn.Sequential(
            # SinusoidalEmbedding(self.time_embed_dim),
            nn.Linear(1,hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim,hidden_dim),
        )
        # self.time_embed = nn.Sequential(
        #     nn.Linear(1, hidden_dim),
        #     nn.SiLU(),
        #     nn.Linear(hidden_dim, hidden_dim)
        # )
        # self.time_embed = nn.Embedding(n_steps, 1)
        # self.model = Unet(in_ch=n_dim, out_ch=n_dim, time_embed_dim=time_embed_dim)
        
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
        
        # self.model = nn.Sequential(
        #     nn.Linear(n_dim+16, 32),
        #     nn.LeakyReLU(),
        #     nn.Linear(32, 64),
        #     # nn.LeakyReLU(),
        #     # nn.Linear(64, 128),
        #     # nn.LeakyReLU(),
        #     # nn.Linear(128, 256),
        #     # nn.LeakyReLU(),
        #     # nn.Linear(256, 128),
        #     # nn.LeakyReLU(),
        #     # nn.Linear(128, 64),
        #     nn.LeakyReLU(),
        #     nn.Linear(64,32),
        #     nn.LeakyReLU(),
        #     nn.Linear(32, n_dim)
        # )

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
        # x = torch.cat([x, t_emb], dim=1)
        # x = x.to(device)
        net_input = torch.cat([x, t_emb], dim=-1)
        net_input = net_input.to(device)
        return self.model(net_input).to(device)
    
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

@torch.no_grad()
def sample(model, x, noise_scheduler, return_intermediate=False): 
    """
    Sample from the model
    
    Args:
        model: DDPM
        x: input data [n_samples, n_dim]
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
        for t in reversed(range(noise_scheduler.__len__())):
            t_tensor = torch.tensor([t], device=device).expand(x.shape[0])
            pred_noise = model(x, t_tensor.unsqueeze(1))
            alpha = noise_scheduler.alphas[t]
            alpha_cumprod = alphas_cumprod[t]
            beta = noise_scheduler.betas[t]
            # noise = torch.randn_like(x) if t > 0 else 0
            noise = 0
            x = (1 / torch.sqrt(alpha)) * (x - (beta / torch.sqrt(1 - alpha_cumprod)) * pred_noise) + torch.sqrt(posterior_variance[t]) * noise
            intermediate.append(x)
        if return_intermediate:
            return intermediate
        return x

if __name__ == "__main__":
    utils.seed_everything(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load dataset
    data_X, data_y = dataset.load_dataset('albatross')
    data_X = data_X.to(device)
    
    num_classes = 0

    noise_scheduler = NoiseScheduler(num_timesteps=150, beta_start=0.00001, beta_end=0.02)
    noise_scheduler.alphas_cumprod = torch.cumprod(noise_scheduler.alphas, axis=0).to(device)

    run_name = "ddpm_64_150_1e-05_0.02_albatross_linear"
    
    model = DDPM(n_dim=64, n_steps=150)
    model = model.to(device)
    model.load_state_dict(torch.load(f'{run_name}/model.pth'))
    
    print(f"Sampling from standard DDPM model...")
    x = torch.from_numpy(np.load('data/albatross_prior_samples.npy')).to(torch.float32)
    x = x.to(device)
    samples = sample(model, x, noise_scheduler).to(device)
    samples = samples.cpu().numpy()
    np.save(f'albatross_samples_reproduce.npy', samples)
    print(f"Samples saved to albatross_samples_reproduce.npy")