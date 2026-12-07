import torch


def parametrize_invertible(A):
    return torch.matrix_exp(A)


def parametrize_orthogonal(A):
    anti_sym_A = A - A.T
    return torch.matrix_exp(anti_sym_A)
