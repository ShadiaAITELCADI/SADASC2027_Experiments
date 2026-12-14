import os
import json
import copy
import torch


class Cloud:
    def __init__(self, cloud_id, model, args):
        self.id = cloud_id
        # We keep the model reference for architecture info only.
        # We do NOT load fog weights into it since fogs may have
        # different architectures (e.g. CNN(1) vs CNN(3)).
        self.global_model = model
        self.args = args
        self.history = []
        self.E_current = None
        # Store the latest state dict separately (no load_state_dict call)
        self.latest_state_dict = None
        self.results_dir = "results_algos/cloud/"
        os.makedirs(self.results_dir, exist_ok=True)

    def receive_from_fog(self, theta_next, reasoning_state, round_num):
        # FIX: just store the state dict — do NOT call load_state_dict
        # because each fog can have a different model architecture
        self.latest_state_dict = copy.deepcopy(theta_next)
        self.E_current = reasoning_state

        self.history.append({
            "round": round_num,
            "reasoning_state": reasoning_state
        })

        round_data = {
            "round": round_num,
            "global_explanation_state": reasoning_state,
            "federation_summary": self._compute_federation_summary()
        }
        with open(os.path.join(self.results_dir,
                               f"cloud_round_{round_num}.json"), "w") as f:
            json.dump(round_data, f, indent=4)

        with open(os.path.join(self.results_dir,
                               "cloud_history.json"), "w") as f:
            json.dump(self.history, f, indent=4)

        print(f"Cloud: Round {round_num} stored.")

    def broadcast(self):
        return self.latest_state_dict, self.E_current

    def _compute_federation_summary(self):
        alignment_trend = []
        stability_trend = []
        entropy_trend = []

        for entry in self.history:
            r = entry.get("reasoning_state", {})
            if not r:
                continue
            agg = r.get("aggregated", {})
            if agg and isinstance(agg, dict):
                alignment_trend.append(agg.get("mean_alignment", 0))
                stability_trend.append(agg.get("mean_stability", 0))
                entropy_trend.append(agg.get("mean_entropy", 0))

        return {
            "alignment_trend": alignment_trend,
            "stability_trend": stability_trend,
            "entropy_trend":   entropy_trend,
            "total_rounds":    len(self.history)
        }

    def generate_final_summary(self, algorithm_name):
        summary = {
            "algorithm":          algorithm_name,
            "total_rounds":       len(self.history),
            "federation_summary": self._compute_federation_summary(),
            "full_history":       self.history
        }
        path = os.path.join(self.results_dir,
                            f"final_summary_{algorithm_name}.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=4)

        print(f"Cloud: Final summary saved for {algorithm_name}.")
        return summary