import torch
import copy
from torch.autograd import Variable
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients


class Edge:
    def __init__(self, edge_id, model, data, optimizer, loss_fn, args):
        self.id = edge_id
        self.model = copy.deepcopy(model)
        self.train_data = data[0]
        self.test_data = data[1]
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        self.explanation_signature = None

        self.explain_dir = f"explanationsnew/edge_{self.id}"
        os.makedirs(self.explain_dir, exist_ok=True)

        try:
            dataset = self.test_data.dataset
            split_size = int(0.8 * len(dataset))
            indices = list(range(len(dataset)))
            support_indices = indices[:split_size]
            query_indices = indices[split_size:]
            support_set = Subset(dataset, support_indices)
            query_set = Subset(dataset, query_indices)
            self.support_set = DataLoader(
                support_set,
                batch_size=self.fedga_dataset.batch_size,
                shuffle=True
            )
            self.query_set = DataLoader(
                query_set,
                batch_size=self.fedga_dataset.batch_size,
                shuffle=True
            )
        except:
            pass

    # ==================================================
    # Local Update (FedAvg)
    # ==================================================
    def local_update(self):
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.args.lr,
            momentum=self.args.momentum
        )
        self.model.train()

        loss = None
        for epoch in range(self.args.local_epochs):
            for batch_idx, (x, y) in enumerate(self.train_data):
                x, y = x.to(self.device), y.to(self.device)
                x, y = Variable(x), Variable(y)

                if self.args.dataset == 'usps':
                    y = torch.tensor([yi.item() for yi in y]).cuda()
                    x = torch.reshape(x, (len(x), 1, 28, 28))

                self.optimizer.zero_grad()
                output = self.model(x)

                try:
                    loss = self.loss_fn(output, y)
                except:
                    y = y.squeeze(1)
                    loss = self.loss_fn(output, y)

                loss.backward()
                self.optimizer.step()

        # Explainability after training
        try:
            cams = self.compute_local_gradcam()
            igs = self.compute_local_integrated_gradients()
            self.explanation_signature = self.compress_explanation(cams, igs)
            print(f"[Edge {self.id}] Signature generated: {self.explanation_signature}")
        except Exception as e:
            print(f"[Edge {self.id}] Explainability skipped: {e}")
            import traceback
            traceback.print_exc()
            self.explanation_signature = None

        return self.model.state_dict(), loss.item(), self.explanation_signature

    # ==================================================
    # Local Update (FedProx)
    # ==================================================
    def local_update_fedprox(self, global_model, mu=0.01):
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.args.lr,
            momentum=self.args.momentum
        )
        self.model.train()

        loss_total = None
        for epoch in range(self.args.local_epochs):
            for batch_idx, (x, y) in enumerate(self.train_data):
                x, y = x.to(self.device), y.to(self.device)
                x, y = Variable(x), Variable(y)

                if self.args.dataset == 'usps':
                    y = torch.tensor([yi.item() for yi in y]).cuda()
                    x = torch.reshape(x, (len(x), 1, 28, 28))

                self.optimizer.zero_grad()
                output = self.model(x)

                try:
                    loss = self.loss_fn(output, y)
                except:
                    y = y.squeeze(1)
                    loss = self.loss_fn(output, y)

                prox_penalty = 0.0
                global_weights = global_model.state_dict()
                for name, param in self.model.named_parameters():
                    if param.requires_grad:
                        prox_penalty += torch.sum(
                            (param - global_weights[name].to(self.device)) ** 2
                        )
                prox_penalty = (mu / 2) * prox_penalty

                loss_total = loss + prox_penalty
                loss_total.backward()
                self.optimizer.step()

        # Explainability after training
        try:
            cams = self.compute_local_gradcam()
            igs = self.compute_local_integrated_gradients()
            self.explanation_signature = self.compress_explanation(cams, igs)
            print(f"[Edge {self.id}] Signature generated: {self.explanation_signature}")
        except Exception as e:
            print(f"[Edge {self.id}] Explainability skipped: {e}")
            import traceback
            traceback.print_exc()
            self.explanation_signature = None

        return self.model.state_dict(), loss_total.item(), self.explanation_signature

    # ==================================================
    # Explainability
    # ==================================================
    def compute_local_gradcam(self, max_samples=4):
        self.model.eval()

        target_layer = None
        for m in reversed(list(self.model.modules())):
            if isinstance(m, torch.nn.Conv2d):
                target_layer = m
                break

        if target_layer is None:
            print(f"[Edge {self.id}] No Conv2d layer found for GradCAM")
            return None

        gradcam = GradCAM(self.model, target_layer)

        x, _ = next(iter(self.train_data))
        x = x[:max_samples].to(self.device)
        x.requires_grad_(True)

        preds = self.model(x).argmax(dim=1)
        cams = []

        for i in range(len(x)):
            cam = gradcam.generate(x[i:i+1], preds[i].item())
            cam_cpu = cam.detach().cpu()
            cams.append(cam_cpu)

            plt.imshow(cam_cpu.squeeze(), cmap="jet")
            plt.axis("off")
            plt.savefig(
                os.path.join(self.explain_dir, f"gradcam_sample_{i}.png"),
                bbox_inches="tight"
            )
            plt.close()

        return torch.stack(cams).detach().cpu()

    def compute_local_integrated_gradients(self, max_samples=4):
        self.model.eval()

        ig = IntegratedGradients(self.model)

        x, _ = next(iter(self.train_data))
        x = x[:max_samples].to(self.device)
        x.requires_grad_(True)

        preds = self.model(x).argmax(dim=1)
        baseline = torch.zeros_like(x)

        attributions = ig.attribute(
            x,
            baselines=baseline,
            target=preds,
            n_steps=50
        )

        attributions = attributions.detach().cpu()
        attributions = attributions.abs()
        attributions = attributions / (attributions.max() + 1e-8)

        for i in range(len(x)):
            ig_map = attributions[i].mean(dim=0)
            plt.imshow(ig_map, cmap="hot")
            plt.axis("off")
            plt.savefig(
                os.path.join(self.explain_dir, f"ig_sample_{i}.png"),
                bbox_inches="tight"
            )
            plt.close()

        return attributions

    def compress_explanation(self, cams, igs=None):
        if cams is None:
            return None

        signature = {
            "gradcam_mean": cams.mean().item(),
            "gradcam_std": cams.std().item(),
            "gradcam_max": cams.max().item(),
        }

        if igs is not None:
            signature.update({
                "ig_mean": igs.mean().item(),
                "ig_std": igs.std().item(),
                "ig_max": igs.max().item(),
            })

        with open(os.path.join(self.explain_dir, "signature.json"), "w") as f:
            json.dump(signature, f, indent=4)

        return signature

    # ==================================================
    # Evaluation
    # ==================================================
    def expected_calibration_error(self, probs, labels, num_bins=15):
        bin_boundaries = torch.linspace(0, 1, num_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]

        confidences, predictions = torch.max(probs, 1)
        accuracies = predictions.eq(labels)

        ece = torch.tensor(0.0)
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return ece.item()

    def evaluate(self, train=True):
        data = self.train_data if train else self.test_data
        self.model.eval()

        correct = 0
        total = 0
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        with torch.no_grad():
            for x, y in data:
                x, y = x.to(self.device), y.to(self.device)

                if self.args.dataset == 'usps':
                    y = torch.tensor([yi.item() for yi in y]).to(self.device)
                    x = torch.reshape(x, (len(x), 1, 28, 28))

                output = self.model(x)
                probs = F.softmax(output, dim=1)

                try:
                    loss = self.loss_fn(output, y)
                except:
                    y = y.squeeze(1)
                    loss = self.loss_fn(output, y)

                total_loss += loss.item()
                _, predicted = torch.max(output, 1)
                total += y.size(0)
                correct += (predicted == y).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())

        accuracy = 100 * correct / total
        ece = self.expected_calibration_error(
            torch.tensor(all_probs),
            torch.tensor(all_labels)
        )

        return total_loss / len(data), accuracy, ece, all_preds, all_labels

    def inner_update(self, global_classification_weights=None, round_num=None):
        self.model.classification.load_state_dict(global_classification_weights)
        # inner_update unpacks 3 values now
        _, loss_update, _ = self.local_update()

        train_loss, train_accuracy, train_ece, train_preds, train_labels = self.evaluate(train=True)
        test_loss, test_accuracy, test_ece, test_preds, test_labels = self.evaluate(train=False)

        if round_num != self.args.epochs:
            classification_optimizer = optim.SGD(
                self.model.classification.parameters(),
                lr=self.args.lr
            )

            for data, target in self.train_data:
                data, target = data.to(self.device), target.to(self.device)

                if self.args.dataset == 'usps':
                    target = torch.tensor([yi.item() for yi in target]).cuda()
                    data = torch.reshape(data, (len(data), 1, 28, 28))

                classification_optimizer.zero_grad()
                output = self.model(data)

                try:
                    loss = self.loss_fn(output, target)
                except:
                    target = target.squeeze(1)
                    loss = self.loss_fn(output, target)

                loss.backward()
                classification_optimizer.step()

        return (
            None,
            loss_update,
            train_accuracy,
            train_ece,
            train_preds,
            train_labels,
            test_loss,
            test_accuracy,
            test_ece,
            test_preds,
            test_labels
        )


# ==================================================
# Grad-CAM Helper Class
# ==================================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, x, class_idx):
        self.model.zero_grad()
        output = self.model(x)
        score = output[:, class_idx].sum()
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1)
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam