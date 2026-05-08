"""
@author: amber
"""
import torch 


class FGM_GCN():
    def __init__(self,model,bias_one="gcnconv1.bias",weight_one="gcnconv1.lin.weight",bias_two="gcnconv2.bias",weight_two="gcnconv2.lin.weight"):
        self.model = model
        self.backup = {}
        self.bias_one = bias_one
        self.weight_one = weight_one
        self.bias_two = bias_two
        self.weight_two = weight_two
        
    def attack(self,epsilon=1.):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)     # norm2 in default
                if norm != 0:
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}
        
class FGM_SAGE():
    def __init__(self,model,bias_one="gcnconv1.lin_l.bias",weight_one="gcnconv1.lin_l.weight",bias_two="gcnconv2.lin_l.bias",weight_two="gcnconv2.lin_r.weight"):
        self.model = model
        self.backup = {}
        self.bias_one = bias_one
        self.weight_one = weight_one
        self.bias_two = bias_two
        self.weight_two = weight_two
        
    def attack(self,epsilon=1.):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)     # norm2 in default
                if norm != 0:
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


        
class FGM_GAT():
    def __init__(self,model,bias_one="gcn1.bias",weight_one="gcn1.lin_src.weight",bias_two="gcn2.bias",weight_two="gcn2.lin_src.weight"):
        self.model = model
        self.backup = {}
        self.bias_one = bias_one
        self.weight_one = weight_one
        self.bias_two = bias_two
        self.weight_two = weight_two
        
    def attack(self,epsilon=1.):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)     # norm2 in default
                if norm != 0:
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (self.bias_two in name) and (self.weight_two in name):
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


class FGM_KANGCN():
    def __init__(self, model, bias_one="conv1.bias", weight_one="conv1.lin.weight", bias_two="conv2.bias",
                 weight_two="conv2.lin.weight"):
        self.model = model
        self.backup = {}
        self.bias_one = bias_one
        self.weight_one = weight_one
        self.bias_two = bias_two
        self.weight_two = weight_two

    def attack(self, epsilon=1.):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (
                    self.bias_two in name) and (self.weight_two in name):
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)  # norm2 in default
                if norm != 0:
                    r_at = epsilon * param.grad / norm
                    param.data.add_(r_at)

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (
                    self.bias_two in name) and (self.weight_two in name):
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}


# class FGM_GAT():
#     def __init__(self, model, bias_one="gat_layer1.bias", weight_one="gat_layer1.lin_src.weight", bias_two="gat_layer2.bias",
#                  weight_two="gat_layer2.lin_src.weight"):
#         self.model = model
#         self.backup = {}
#         self.bias_one = bias_one
#         self.weight_one = weight_one
#         self.bias_two = bias_two
#         self.weight_two = weight_two
#
#     def attack(self, epsilon=1.):
#         for name, param in self.model.named_parameters():
#             if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (
#                     self.bias_two in name) and (self.weight_two in name):
#                 self.backup[name] = param.data.clone()
#                 norm = torch.norm(param.grad)  # norm2 in default
#                 if norm != 0:
#                     r_at = epsilon * param.grad / norm
#                     param.data.add_(r_at)
#
#     def restore(self):
#         for name, param in self.model.named_parameters():
#             if param.requires_grad and (self.bias_one in name) and (self.weight_one in name) and (
#                     self.bias_two in name) and (self.weight_two in name):
#                 assert name in self.backup
#                 param.data = self.backup[name]
#         self.backup = {}


class FGM_kanGAT():
    def __init__(self, model, epsilon=1.0, bias_one="gat_layer1.bias", weight_one="gat_layer1.lin_src.weight", bias_two="gat_layer2.bias",
                 weight_two="gat_layer2.lin_src.weight"):
        self.model = model
        self.epsilon = epsilon
        self.backup = {}
        self.bias_one = bias_one
        self.weight_one = weight_one
        self.bias_two = bias_two
        self.weight_two = weight_two

    def attack(self):
        """
        This method applies the adversarial perturbation (FGM) on the model parameters.
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name or self.weight_one in name or self.bias_two in name or self.weight_two in name):
                self.backup[name] = param.data.clone()  # Backup the original parameters
                norm = torch.norm(param.grad)  # Compute the L2 norm of the gradients
                if norm != 0:
                    r_at = self.epsilon * param.grad / norm  # Compute the perturbation
                    param.data.add_(r_at)  # Apply the perturbation

    def restore(self):
        """
        This method restores the original model parameters after an attack.
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad and (self.bias_one in name or self.weight_one in name or self.bias_two in name or self.weight_two in name):
                assert name in self.backup
                param.data = self.backup[name]  # Restore the original parameters
        self.backup = {}
