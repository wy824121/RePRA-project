import numpy as np
from typing import List, Tuple, Optional, Dict

class ResidualPursuitRetriever:

    def __init__(
        self,
        coarse_size: int = 20,
        residual_threshold: float = 0.1,
        max_candidates: int = 10,
    ):
        self.coarse_size = coarse_size
        self.residual_threshold = residual_threshold
        self.max_candidates = max_candidates

    def _center_channel_wise(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:

        if x.ndim == 1:
            mean_val = np.mean(x)
            return x - mean_val, mean_val
        else:
            mean_val = np.mean(x, axis=0, keepdims=False)
            return x - mean_val[np.newaxis, :], mean_val

    def _multivariate_pearson(
        self, query_centered: np.ndarray, candidate_centered: np.ndarray
    ) -> float:

        T, C = query_centered.shape
        rho_sum = 0.0
        valid_channels = 0

        for c in range(C):
            z_c = query_centered[:, c]
            a_c = candidate_centered[:, c]

            norm_z = np.linalg.norm(z_c)
            norm_a = np.linalg.norm(a_c)

            if norm_z > 1e-12 and norm_a > 1e-12:
                rho_c = np.dot(z_c, a_c) / (norm_z * norm_a)
                rho_sum += rho_c
                valid_channels += 1

        if valid_channels == 0:
            return 0.0

        return rho_sum / C

    def _multivariate_pearson_batch(
        self,
        query_centered: np.ndarray,
        candidate_inputs: np.ndarray,
        chunk_size: int = 32768,
    ) -> np.ndarray:

        N, T, C = candidate_inputs.shape
        q_norm = np.linalg.norm(query_centered, axis=0)
        rho = np.zeros(N, dtype=np.float64)

        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            cand = candidate_inputs[start:end].astype(np.float64, copy=True)
            cand -= cand.mean(axis=1, keepdims=True)
            a_norm = np.linalg.norm(cand, axis=1)
            dots = np.einsum("ntc,tc->nc", cand, query_centered)
            denom = a_norm * q_norm[None, :]
            valid = (a_norm > 1e-12) & (q_norm[None, :] > 1e-12)
            safe_denom = np.where(valid, denom, 1.0)
            contrib = np.where(valid, dots / safe_denom, 0.0)
            rho[start:end] = contrib.sum(axis=1) / C

        return rho

    def _coarse_screening(
        self,
        query: np.ndarray,
        candidate_inputs,
    ) -> Tuple[List[int], List[float]]:

        query_centered, _ = self._center_channel_wise(query)

        if isinstance(candidate_inputs, np.ndarray):
            rho = self._multivariate_pearson_batch(query_centered, candidate_inputs)
            indices = np.arange(len(rho))

            order = np.lexsort((indices, -rho))
            M = min(self.coarse_size, len(order))
            top_indices = order[:M].tolist()
            top_correlations = [float(rho[i]) for i in top_indices]
            return top_indices, top_correlations

        correlations = []
        for idx, cand in enumerate(candidate_inputs):
            cand_centered, _ = self._center_channel_wise(cand)
            rho = self._multivariate_pearson(query_centered, cand_centered)
            correlations.append((idx, rho))

        correlations.sort(key=lambda x: (-x[1], x[0]))

        M = min(self.coarse_size, len(correlations))
        top = correlations[:M]
        top_indices = [idx for idx, _ in top]
        top_correlations = [rho for _, rho in top]

        return top_indices, top_correlations

    def _orthogonal_projection(
        self,
        selected_centered: List[np.ndarray],
        query_centered: np.ndarray,
        candidate_centered: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:

        T, C = query_centered.shape
        residual = np.zeros_like(query_centered)
        ortho_component = np.zeros_like(candidate_centered)

        if len(selected_centered) == 0:
            return query_centered.copy(), candidate_centered.copy()

        for c in range(C):

            A = np.column_stack([s[:, c] for s in selected_centered])

            A_pinv = np.linalg.pinv(A)

            z_c = query_centered[:, c]
            proj_z = A @ (A_pinv @ z_c)
            residual[:, c] = z_c - proj_z

            a_c = candidate_centered[:, c]
            proj_a = A @ (A_pinv @ a_c)
            ortho_component[:, c] = a_c - proj_a

        return residual, ortho_component

    def _marginal_energy_gain(
        self,
        residual: np.ndarray,
        ortho_component: np.ndarray,
    ) -> float:

        C = residual.shape[1] if residual.ndim > 1 else 1
        delta_E = 0.0

        if residual.ndim == 1:
            residual = residual.reshape(-1, 1)
            ortho_component = ortho_component.reshape(-1, 1)

        for c in range(C):
            r_c = residual[:, c]
            u_c = ortho_component[:, c]
            norm_u = np.linalg.norm(u_c)

            if norm_u > 1e-12:

                beta = np.dot(r_c, u_c) / (norm_u ** 2)

                delta_E += (np.dot(r_c, u_c) ** 2) / (norm_u ** 2)

        return delta_E

    def _joint_refit(
        self,
        selected_centered: List[np.ndarray],
        query_centered: np.ndarray,
    ) -> np.ndarray:

        T, C = query_centered.shape
        residual = np.zeros_like(query_centered)

        if len(selected_centered) == 0:
            return query_centered.copy()

        for c in range(C):
            A = np.column_stack([s[:, c] for s in selected_centered])
            z_c = query_centered[:, c]

            alpha, _, _, _ = np.linalg.lstsq(A, z_c, rcond=None)
            fitted = A @ alpha
            residual[:, c] = z_c - fitted

        return residual

    def retrieve(
        self,
        query_input: np.ndarray,
        candidate_inputs,
        candidate_outputs=None,
    ) -> Dict:

        if query_input.ndim == 1:
            query_input = query_input.reshape(-1, 1)
        if isinstance(candidate_inputs, np.ndarray):
            if candidate_inputs.ndim == 2:
                candidate_inputs = candidate_inputs[:, :, None]
            if isinstance(candidate_outputs, np.ndarray) and candidate_outputs.ndim == 2:
                candidate_outputs = candidate_outputs[:, :, None]
        else:
            candidate_inputs = [
                c.reshape(-1, 1) if c.ndim == 1 else c for c in candidate_inputs
            ]
            if candidate_outputs is not None:
                candidate_outputs = [
                    o.reshape(-1, 1) if o.ndim == 1 else o
                    for o in candidate_outputs
                ]

        N = len(candidate_inputs)
        if N == 0:
            return {
                "selected_indices": [],
                "selected_inputs": [],
                "selected_outputs": [],
                "num_candidates": 0,
                "residual_ratio": 1.0,
                "marginal_gains": [],
                "termination_reason": "empty_repo",
            }

        query_centered, _ = self._center_channel_wise(query_input)

        E0 = np.sum(query_centered ** 2)

        if E0 < 1e-12:
            return {
                "selected_indices": [0],
                "selected_inputs": [candidate_inputs[0]],
                "selected_outputs": (
                    [candidate_outputs[0]]
                    if candidate_outputs is not None and len(candidate_outputs) > 0
                    else []
                ),
                "num_candidates": 1,
                "residual_ratio": 0.0,
                "marginal_gains": [],
                "termination_reason": "degenerate",
            }

        coarse_indices, coarse_correlations = self._coarse_screening(
            query_input, candidate_inputs
        )

        if len(coarse_indices) == 0:
            return {
                "selected_indices": [],
                "selected_inputs": [],
                "selected_outputs": [],
                "num_candidates": 0,
                "residual_ratio": 1.0,
                "marginal_gains": [],
                "termination_reason": "no_candidates",
            }

        candidates_centered = {}
        for c_idx in coarse_indices:
            cand_centered, _ = self._center_channel_wise(candidate_inputs[c_idx])
            candidates_centered[c_idx] = cand_centered

        selected_indices = []
        selected_centered_list = []
        marginal_gains = []
        current_residual = query_centered.copy()
        termination_reason = "max_k"
        C = query_centered.shape[1]

        K_max = min(self.max_candidates, len(coarse_indices))

        for _ in range(K_max):

            projectors = []
            if selected_centered_list:
                for c in range(C):
                    A = np.column_stack([s[:, c] for s in selected_centered_list])
                    projectors.append((A, np.linalg.pinv(A)))

            best_gain = -1.0
            best_idx = -1

            for c_idx in coarse_indices:
                if c_idx in selected_indices:
                    continue

                cand_centered = candidates_centered[c_idx]

                if not projectors:
                    ortho_comp = cand_centered
                else:
                    ortho_comp = np.empty_like(cand_centered)
                    for c in range(C):
                        A, A_pinv = projectors[c]
                        a_c = cand_centered[:, c]
                        ortho_comp[:, c] = a_c - A @ (A_pinv @ a_c)

                delta_E = self._marginal_energy_gain(current_residual, ortho_comp)

                if delta_E > best_gain:
                    best_gain = delta_E
                    best_idx = c_idx

            if best_gain < 1e-12 or best_idx == -1:
                termination_reason = "no_gain"
                break

            selected_indices.append(best_idx)
            selected_centered_list.append(candidates_centered[best_idx])
            marginal_gains.append(best_gain / E0)

            current_residual = self._joint_refit(
                selected_centered_list, query_centered
            )

            residual_energy = np.sum(current_residual ** 2)
            s = residual_energy / E0

            if s <= self.residual_threshold:
                termination_reason = "threshold"
                break
        else:
            termination_reason = "max_k"

        if len(selected_indices) == 0:
            selected_indices = [coarse_indices[0]]
            termination_reason = "fallback"
            current_residual = self._joint_refit(
                [candidates_centered[selected_indices[0]]], query_centered
            )

        residual_ratio = np.sum(current_residual ** 2) / E0

        result = {
            "selected_indices": selected_indices,
            "selected_inputs": [candidate_inputs[i] for i in selected_indices],
            "selected_outputs": (
                [candidate_outputs[i] for i in selected_indices]
                if candidate_outputs is not None
                else []
            ),
            "num_candidates": len(selected_indices),
            "residual_ratio": float(residual_ratio),
            "marginal_gains": [float(g) for g in marginal_gains],
            "termination_reason": termination_reason,
        }

        return result

    def retrieve_batch(
        self,
        query_batch: List[np.ndarray],
        candidate_inputs: List[np.ndarray],
        candidate_outputs: Optional[List[np.ndarray]] = None,
    ) -> List[Dict]:

        results = []
        for query in query_batch:
            results.append(self.retrieve(query, candidate_inputs, candidate_outputs))
        return results
