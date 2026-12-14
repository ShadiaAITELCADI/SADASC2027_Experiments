import torch
import copy
import json
import os
from Entities.edge import Edge
from Aggregation.FedGA import FedGA
from torch.utils.data import DataLoader, Subset
import math


class Fog:
    def __init__(self, fog_id, model, data, optimizer, loss_fn, args, method, fedga_dataset=None):
        self.id = fog_id
        self.edges = []
        self.global_model = copy.deepcopy(model)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.global_model.to(self.device)
        self.data = data
        self.method = method
        self.last_reasoning_state = {}

        try:
            self.fedga_dataset = fedga_dataset
            dataset = self.fedga_dataset.dataset
            split_size = int(0.8 * len(dataset))
            indices = list(range(len(dataset)))
            support_indices = indices[:split_size]
            query_indices = indices[split_size:]
            support_set = Subset(dataset, support_indices)
            query_set = Subset(dataset, query_indices)
            self.support_set = DataLoader(support_set, batch_size=self.fedga_dataset.batch_size, shuffle=True)
            self.query_set = DataLoader(query_set, batch_size=self.fedga_dataset.batch_size, shuffle=True)
        except:
            pass

        for i in range(args.num_users):
            edge_data = data[i]
            edge = Edge(i, model, edge_data, optimizer, loss_fn, args)
            self.edges.append(edge)

        self.results_dir = f"results_algos/{self.method}_{self.args.num_users}_{self.args.local_epochs}/fog{self.id}/"
        os.makedirs(self.results_dir, exist_ok=True)

    # ==================================================
    # Helper
    # ==================================================
    def safe_mean(self, data):
        return sum(data) / len(data) if len(data) > 0 and not math.isnan(sum(data)) else 0

    # ==================================================
    # FedAvg / FedProx Training Loop
    # ==================================================
    def federated_training(self):
        previous_signatures = {}

        for round_num in range(self.args.epochs + 1):
            print(f"Fog {self.id}: Starting round {round_num + 1}/{self.args.epochs}")

            local_weights = []
            round_train_loss = []
            round_train_accuracy = []
            round_train_f1 = []
            round_test_loss = []
            round_test_accuracy = []
            round_test_f1 = []
            round_train_ece = []
            round_test_ece = []
            client_accuracies = []
            round_edges = {}
            round_explanations = {}

            # ── per-edge loop ──────────────────────────────────────────────
            for edge in self.edges:
                global_weights = self.global_model.state_dict()
                edge.model.load_state_dict(copy.deepcopy(global_weights))

                if self.method in ('Fedprox', 'Fed_prox'):
                    local_weight, loss, explanation_signature = \
                        edge.local_update_fedprox(self.global_model)
                else:
                    local_weight, loss, explanation_signature = \
                        edge.local_update()

                round_train_loss.append(loss)
                local_weights.append(local_weight)
                round_explanations[edge.id] = explanation_signature

                train_loss, train_accuracy, train_ece, \
                    train_preds, train_labels = edge.evaluate(train=True)
                test_loss, test_accuracy, test_ece, \
                    test_preds, test_labels = edge.evaluate(train=False)

                client_accuracies.append(test_accuracy)
                round_train_accuracy.append(train_accuracy)
                round_train_f1.append(self.compute_f1(train_preds, train_labels))
                round_test_loss.append(test_loss)
                round_test_accuracy.append(test_accuracy)
                round_test_f1.append(self.compute_f1(test_preds, test_labels))
                round_train_ece.append(train_ece)
                round_test_ece.append(test_ece)

                round_edges[edge.id] = {
                    "Train Loss":     loss      if not math.isnan(loss)      else 0,
                    "Train Accuracy": train_accuracy,
                    "Train F1":       self.compute_f1(train_preds, train_labels),
                    "Train ECE":      train_ece if not math.isnan(train_ece) else 0,
                    "Test Loss":      test_loss if not math.isnan(test_loss) else 0,
                    "Test Accuracy":  test_accuracy,
                    "Test F1":        self.compute_f1(test_preds, test_labels),
                    "Test ECE":       test_ece  if not math.isnan(test_ece)  else 0,
                }
            # ── end per-edge loop ──────────────────────────────────────────

            # Aggregate weights
            if round_num != self.args.epochs:
                if self.method in ("FedGA", "Fed_GA", "Fed_GA2"):
                    global_weights = self.fedga_aggregate(local_weights)
                else:
                    global_weights = self.fedavg_aggregate(local_weights)
                self.global_model.load_state_dict(global_weights)

            # Worst-10% accuracy
            if len(self.edges) > 0:
                num_worst_clients = max(1, len(self.edges) // 10)
                worst_10_percent_acc = self.safe_mean(sorted(client_accuracies)[:num_worst_clients])
            else:
                worst_10_percent_acc = 0

            # Explainability aggregation
            aggregated_explanation_signature = self.aggregate_explanations(round_explanations)

            # Reasoning metrics
            reasoning_metrics = self.compute_reasoning_metrics(
                round_explanations,
                aggregated_explanation_signature,
                previous_signatures
            )
            aggregated_reasoning = self.aggregate_reasoning_metrics(reasoning_metrics)

            # Update previous_signatures for next round
            previous_signatures = {
                eid: sig for eid, sig in round_explanations.items()
                if sig is not None
            }

            results = {
                "Round":                             round_num,
                "Train Loss":                        self.safe_mean(round_train_loss),
                "Train Accuracy":                    self.safe_mean(round_train_accuracy),
                "Train F1":                          self.safe_mean(round_train_f1),
                "Train ECE":                         self.safe_mean(round_train_ece),
                "Test Loss":                         self.safe_mean(round_test_loss),
                "Test Accuracy":                     self.safe_mean(round_test_accuracy),
                "Test F1":                           self.safe_mean(round_test_f1),
                "Test ECE":                          self.safe_mean(round_test_ece),
                "Worst 10% Accuracy":                worst_10_percent_acc,
                "Edges":                             round_edges,
                "Explanation Signatures (Clients)":  round_explanations,
                "Aggregated Explanation Signature":  aggregated_explanation_signature,
                "Reasoning Metrics (Clients)":       reasoning_metrics,
                "Aggregated Reasoning Metrics":      aggregated_reasoning,
            }

            with open(os.path.join(self.results_dir, f"round_{round_num + 1}.json"), "w") as f:
                json.dump(results, f, indent=4)

            print(f"Fog {self.id}: Round {round_num} - Results saved.")

        # ── OUTSIDE the for loop — store final reasoning state for Cloud ──
        self.last_reasoning_state = {
            "aggregated": aggregated_reasoning
        }

    # ==================================================
    # FedGA meta inner
    # ==================================================
    def fedga_meta_inner(self, global_classification_weights=None, round_num=None):
        print(f"Fog {self.id}: Starting round {round_num + 1}/{self.args.epochs}")

        local_weights = []
        round_train_loss = []
        round_train_accuracy = []
        round_train_f1 = []
        round_test_loss = []
        round_test_accuracy = []
        round_test_f1 = []
        round_train_ece = []
        round_test_ece = []
        client_accuracies = []
        round_edges = {}

        if global_classification_weights is not None:
            self.global_model.classification.load_state_dict(global_classification_weights)

        for edge in self.edges:
            global_weights = self.global_model.classification.state_dict()
            edge.model.classification.load_state_dict(copy.deepcopy(global_weights))

            local_weight, loss, _ = edge.local_update()

            round_train_loss.append(loss)
            local_weights.append(copy.deepcopy(edge.model.classification.state_dict()))

            train_loss, train_accuracy, train_ece, train_preds, train_labels = edge.evaluate(train=True)
            test_loss, test_accuracy, test_ece, test_preds, test_labels = edge.evaluate(train=False)
            client_accuracies.append(test_accuracy)

            round_train_accuracy.append(train_accuracy)
            round_train_f1.append(self.compute_f1(train_preds, train_labels))
            round_test_loss.append(test_loss)
            round_test_accuracy.append(test_accuracy)
            round_test_f1.append(self.compute_f1(test_preds, test_labels))
            round_train_ece.append(train_ece)
            round_test_ece.append(test_ece)

            round_edges[edge.id] = {
                "Train Loss":     loss      if not math.isnan(loss)      else 0,
                "Train Accuracy": train_accuracy,
                "Train F1":       self.compute_f1(train_preds, train_labels),
                "Train ECE":      train_ece if not math.isnan(train_ece) else 0,
                "Test Loss":      test_loss if not math.isnan(test_loss) else 0,
                "Test Accuracy":  test_accuracy,
                "Test F1":        self.compute_f1(test_preds, test_labels),
                "Test ECE":       test_ece  if not math.isnan(test_ece)  else 0,
            }

        if len(self.edges) > 0:
            num_worst_clients = max(1, len(self.edges) // 10)
            worst_10_percent_acc = self.safe_mean(sorted(client_accuracies)[:num_worst_clients])
        else:
            worst_10_percent_acc = 0

        results = {
            "Round":            round_num,
            "Train Loss":       self.safe_mean(round_train_loss),
            "Train Accuracy":   self.safe_mean(round_train_accuracy),
            "Train F1":         self.safe_mean(round_train_f1),
            "Train ECE":        self.safe_mean(round_train_ece),
            "Test Loss":        self.safe_mean(round_test_loss),
            "Test Accuracy":    self.safe_mean(round_test_accuracy),
            "Test F1":          self.safe_mean(round_test_f1),
            "Test ECE":         self.safe_mean(round_test_ece),
            "Worst 10% Accuracy": worst_10_percent_acc,
            "Edges":            round_edges,
        }

        with open(os.path.join(self.results_dir, f"round_{round_num + 1}.json"), "w") as f:
            json.dump(results, f, indent=4)

        if round_num != self.args.epochs:
            global_weights = FedGA(local_weights, self.global_model, self.support_set, self.args.dataset, round_num)
            self.global_model.classification.load_state_dict(global_weights)
            self.inner_update_maml()
            classification_grads = self.evaluate_on_query_set()
            return classification_grads
        else:
            return None

    # ==================================================
    # Aggregation
    # ==================================================
    def fedga_aggregate(self, local_weights):
        global_weights = FedGA(local_weights, self.global_model, self.fedga_dataset, self.args.dataset)
        return global_weights

    def fedavg_aggregate(self, local_weights):
        global_weights = copy.deepcopy(local_weights[0])
        for key in global_weights.keys():
            for i in range(1, len(local_weights)):
                global_weights[key] += local_weights[i][key]
            global_weights[key] = torch.div(global_weights[key], len(local_weights))
        return global_weights

    # ==================================================
    # Classification layers
    # ==================================================
    def get_classification_layers(self, global_weights=None, round_num=None):
        print(f"Fog {self.id}: Getting classification layers for round {round_num + 1}")

        local_weights = []
        round_train_loss = []
        round_train_accuracy = []
        round_train_f1 = []
        round_test_loss = []
        round_test_accuracy = []
        round_test_f1 = []
        round_train_ece = []
        round_test_ece = []
        client_accuracies = []
        round_edges = {}
        classification_layers = []

        for edge in self.edges:
            if global_weights is not None:
                edge.model.classification.load_state_dict(copy.deepcopy(global_weights))

            if self.method in ('Fedprox', 'Fed_prox'):
                _, loss, _ = edge.local_update_fedprox(self.global_model)
            else:
                _, loss, _ = edge.local_update()

            classification_layers.append(edge.model.classification.state_dict())
            round_train_loss.append(loss)

            train_loss, train_accuracy, train_ece, train_preds, train_labels = edge.evaluate(train=True)
            test_loss, test_accuracy, test_ece, test_preds, test_labels = edge.evaluate(train=False)
            client_accuracies.append(test_accuracy)

            round_train_accuracy.append(train_accuracy)
            round_train_f1.append(self.compute_f1(train_preds, train_labels))
            round_test_loss.append(test_loss)
            round_test_accuracy.append(test_accuracy)
            round_test_f1.append(self.compute_f1(test_preds, test_labels))
            round_train_ece.append(train_ece)
            round_test_ece.append(test_ece)

            round_edges[edge.id] = {
                "Train Loss":     loss      if not math.isnan(loss)      else 0,
                "Train Accuracy": train_accuracy,
                "Train F1":       self.compute_f1(train_preds, train_labels),
                "Train ECE":      train_ece if not math.isnan(train_ece) else 0,
                "Test Loss":      test_loss if not math.isnan(test_loss) else 0,
                "Test Accuracy":  test_accuracy,
                "Test F1":        self.compute_f1(test_preds, test_labels),
                "Test ECE":       test_ece  if not math.isnan(test_ece)  else 0,
            }

        if len(self.edges) > 0:
            num_worst_clients = max(1, len(self.edges) // 10)
            worst_10_percent_acc = self.safe_mean(sorted(client_accuracies)[:num_worst_clients])
        else:
            worst_10_percent_acc = 0

        results = {
            "Round":            round_num,
            "Train Loss":       self.safe_mean(round_train_loss),
            "Train Accuracy":   self.safe_mean(round_train_accuracy),
            "Train F1":         self.safe_mean(round_train_f1),
            "Train ECE":        self.safe_mean(round_train_ece),
            "Test Loss":        self.safe_mean(round_test_loss),
            "Test Accuracy":    self.safe_mean(round_test_accuracy),
            "Test F1":          self.safe_mean(round_test_f1),
            "Test ECE":         self.safe_mean(round_test_ece),
            "Worst 10% Accuracy": worst_10_percent_acc,
            "Edges":            round_edges,
        }

        with open(os.path.join(self.results_dir, f"round_{round_num + 1}.json"), "w") as f:
            json.dump(results, f, indent=4)

        return classification_layers

    # ==================================================
    # MAML
    # ==================================================
    def inner_update_maml(self):
        print(f"Fog {self.id}: Starting inner update")
        classification_optimizer = torch.optim.SGD(
            self.global_model.classification.parameters(), lr=self.args.lr)

        for batch_idx, (data, target) in enumerate(self.support_set):
            data, target = data.to(self.device), target.to(self.device)
            if self.args.dataset == 'usps':
                target = torch.tensor([t.item() for t in target]).cuda()
                data = torch.reshape(data, (len(data), 1, 28, 28))

            classification_optimizer.zero_grad()
            output = self.global_model(data)
            try:
                loss = self.loss_fn(output, target)
            except:
                target = target.squeeze(1)
                loss = self.loss_fn(output, target)

            loss.backward()
            classification_optimizer.step()

        return self.global_model.classification.state_dict()

    def evaluate_on_query_set(self):
        self.global_model.eval()
        classification_grads = {}

        for param in self.global_model.parameters():
            param.requires_grad = False
        for param in self.global_model.classification.parameters():
            param.requires_grad = True

        with torch.enable_grad():
            for data, target in self.query_set:
                data, target = data.to(self.device), target.to(self.device)
                if self.args.dataset == 'usps':
                    target = torch.tensor([t.item() for t in target]).cuda()
                    data = torch.reshape(data, (len(data), 1, 28, 28))

                output = self.global_model(data)
                try:
                    loss = self.loss_fn(output, target)
                except:
                    target = target.squeeze(1)
                    loss = self.loss_fn(output, target)

                loss.backward()

                for name, param in self.global_model.classification.named_parameters():
                    if param.grad is not None:
                        classification_grads[name] = param.grad.clone().detach()
                break

        for param in self.global_model.parameters():
            param.requires_grad = True

        return self.global_model.classification.state_dict()

    # ==================================================
    # MAML edges
    # ==================================================
    def MAML_edges(self, global_classification_weights=None, round_num=None):
        list_classification_grads = []
        round_train_loss = []
        round_train_accuracy = []
        round_train_f1 = []
        round_test_loss = []
        round_test_accuracy = []
        round_test_f1 = []
        round_train_ece = []
        round_test_ece = []
        client_accuracies = []
        round_edges = {}

        for edge in self.edges:
            weights = (self.global_model.classification.state_dict()
                       if global_classification_weights is None
                       else global_classification_weights)

            (classification_grads, loss_update,
             train_accuracy, train_ece, train_preds, train_labels,
             test_loss, test_accuracy, test_ece,
             test_preds, test_labels) = edge.inner_update(weights, round_num)

            list_classification_grads.append(classification_grads)
            round_train_loss.append(loss_update)
            round_train_accuracy.append(train_accuracy)
            round_train_f1.append(self.compute_f1(train_preds, train_labels))
            round_test_loss.append(test_loss)
            round_test_accuracy.append(test_accuracy)
            round_test_f1.append(self.compute_f1(test_preds, test_labels))
            round_train_ece.append(train_ece)
            round_test_ece.append(test_ece)
            client_accuracies.append(test_accuracy)

            round_edges[edge.id] = {
                "Train Loss":     loss_update if not math.isnan(loss_update) else 0,
                "Train Accuracy": train_accuracy,
                "Train F1":       self.compute_f1(train_preds, train_labels),
                "Train ECE":      train_ece   if not math.isnan(train_ece)   else 0,
                "Test Loss":      test_loss   if not math.isnan(test_loss)   else 0,
                "Test Accuracy":  test_accuracy,
                "Test F1":        self.compute_f1(test_preds, test_labels),
                "Test ECE":       test_ece    if not math.isnan(test_ece)    else 0,
            }

        if len(self.edges) > 0:
            num_worst_clients = max(1, len(self.edges) // 10)
            worst_10_percent_acc = self.safe_mean(sorted(client_accuracies)[:num_worst_clients])
        else:
            worst_10_percent_acc = 0

        results = {
            "Round":            round_num,
            "Train Loss":       self.safe_mean(round_train_loss),
            "Train Accuracy":   self.safe_mean(round_train_accuracy),
            "Train F1":         self.safe_mean(round_train_f1),
            "Train ECE":        self.safe_mean(round_train_ece),
            "Test Loss":        self.safe_mean(round_test_loss),
            "Test Accuracy":    self.safe_mean(round_test_accuracy),
            "Test F1":          self.safe_mean(round_test_f1),
            "Test ECE":         self.safe_mean(round_test_ece),
            "Worst 10% Accuracy": worst_10_percent_acc,
            "Edges":            round_edges,
        }

        with open(os.path.join(self.results_dir, f"round_{round_num + 1}.json"), "w") as f:
            json.dump(results, f, indent=4)

        print(f"Fog {self.id}: Round {round_num} - Results saved.")
        return list_classification_grads

    # ==================================================
    # Explainability
    # ==================================================
    def aggregate_explanations(self, round_explanations):
        valid = {k: v for k, v in round_explanations.items() if v is not None}
        if not valid:
            return None

        aggregated = {}
        keys = next(iter(valid.values())).keys()

        for k in keys:
            values = [valid[c][k] for c in valid if k in valid[c]]
            t = torch.tensor(values)
            aggregated[k] = {
                "mean": float(t.mean()),
                "std":  float(t.std()),
                "max":  float(t.max()),
            }

        return aggregated

    def compute_reasoning_metrics(self, round_explanations,
                                  aggregated_signature,
                                  previous_signatures):
        reasoning_metrics = {}

        if not aggregated_signature:
            return {}

        sagg_values = []
        for k in sorted(aggregated_signature.keys()):
            v = aggregated_signature[k]
            sagg_values.append(v["mean"] if isinstance(v, dict) else float(v))
        sagg_tensor = torch.tensor(sagg_values, dtype=torch.float32)

        for client_id, sig in round_explanations.items():
            if sig is None:
                reasoning_metrics[client_id] = {
                    "alignment": None,
                    "stability": None,
                    "entropy":   None,
                }
                continue

            si_values = [sig[k] for k in sorted(sig.keys())]
            si_tensor = torch.tensor(si_values, dtype=torch.float32)

            # Alignment
            dot  = torch.dot(si_tensor, sagg_tensor)
            norm = torch.norm(si_tensor) * torch.norm(sagg_tensor)
            alignment = (dot / (norm + 1e-8)).item()

            # Stability
            if (previous_signatures is not None
                    and client_id in previous_signatures
                    and previous_signatures[client_id] is not None):
                prev_values = [previous_signatures[client_id][k]
                               for k in sorted(previous_signatures[client_id].keys())]
                prev_tensor = torch.tensor(prev_values, dtype=torch.float32)
                stability = torch.norm(si_tensor - prev_tensor).item()
            else:
                stability = 0.0

            # Entropy
            abs_values = torch.abs(si_tensor)
            p = abs_values / (abs_values.sum() + 1e-8)
            p = torch.clamp(p, min=1e-8)
            entropy = (-p * torch.log(p)).sum().item()

            reasoning_metrics[client_id] = {
                "alignment": round(alignment, 6),
                "stability": round(stability, 6),
                "entropy":   round(entropy, 6),
            }

        return reasoning_metrics

    def aggregate_reasoning_metrics(self, reasoning_metrics):
        import statistics

        alignments  = [v["alignment"] for v in reasoning_metrics.values() if v.get("alignment") is not None]
        stabilities = [v["stability"] for v in reasoning_metrics.values() if v.get("stability") is not None]
        entropies   = [v["entropy"]   for v in reasoning_metrics.values() if v.get("entropy")   is not None]

        return {
            "mean_alignment":  round(statistics.mean(alignments),   6) if alignments           else 0,
            "std_alignment":   round(statistics.stdev(alignments),  6) if len(alignments) > 1  else 0,
            "mean_stability":  round(statistics.mean(stabilities),  6) if stabilities          else 0,
            "std_stability":   round(statistics.stdev(stabilities), 6) if len(stabilities) > 1 else 0,
            "mean_entropy":    round(statistics.mean(entropies),    6) if entropies            else 0,
            "std_entropy":     round(statistics.stdev(entropies),   6) if len(entropies) > 1   else 0,
        }

    # ==================================================
    # Utilities
    # ==================================================
    def compute_f1(self, preds, labels):
        from sklearn.metrics import f1_score
        return f1_score(labels, preds, average="macro")