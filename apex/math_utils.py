import torch

def parametrize_invertible(A):
    return torch.matrix_exp(A)

def parametrize_orthogonal(A):
    anti_sym_A = A - A.T
    return torch.matrix_exp(anti_sym_A)

class BernsteinEstimator:
    def __init__(self, length, device="cuda"):
        self.length = length
        self.n = torch.tensor(length - 1,  device=device)
        self.k = torch.arange(length, device=device)
        self.n_choose_k = torch.exp(
            torch.lgamma(self.n + 1) - torch.lgamma((self.n - self.k) + 1) - torch.lgamma(self.k + 1)
        )

    @torch.no_grad
    def estimate(self, p_k, q):
        p_k = torch.sort(p_k)[0]
        p_q = torch.pow(q, self.n - self.k) * torch.pow(1 - q, self.k) * self.n_choose_k
        p_q = p_q * p_k
        return p_q.sum()
    