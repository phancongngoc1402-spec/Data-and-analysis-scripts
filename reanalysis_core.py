from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats
from artifact_tool import Blob, SpreadsheetFile

INPUT_XLSX = Path('/mnt/data/data_air.xlsx')
OUTPUT_JSON = Path('/mnt/data/analysis_results.json')

TYPE_LABELS = {
    'T': 'recreational/coastal',
    'I': 'industrial',
    'L': 'landfill',
    'U': 'urban/traffic',
}
ROUTINE_LOQ = {'SO2': 43.0, 'NO2': 17.0}


def load_records(path: Path = INPUT_XLSX) -> list[dict[str, Any]]:
    wb = SpreadsheetFile.import_xlsx(Blob.load(str(path)))
    sheet = wb.worksheets.get_item('data')
    rows = sheet.get_range('A1:F93').values
    headers = [str(x).strip() for x in rows[0]]
    records: list[dict[str, Any]] = []
    for row in rows[1:]:
        rec = dict(zip(headers, row))
        rec['Point'] = str(rec['Point']).strip()
        rec['Round'] = int(rec['Round'])
        rec['Type'] = rec['Point'][0]
        rec['TSP'] = float(rec['TSP'])
        rec['Noise'] = float(rec['Noise'])
        records.append(rec)
    return records


def parse_gas(value: Any, variable: str) -> tuple[bool, float | None, float | None]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        x = float(value)
        if x <= 0:
            return True, ROUTINE_LOQ[variable], None
        return False, None, x
    text = str(value).strip().upper()
    if text == 'ND':
        return True, ROUTINE_LOQ[variable], None
    if text.startswith('<'):
        return True, float(text[1:].strip()), None
    x = float(text)
    if x <= 0:
        return True, ROUTINE_LOQ[variable], None
    return False, None, x


def add_censor_fields(records: list[dict[str, Any]]) -> None:
    for rec in records:
        for variable in ('SO2', 'NO2'):
            censored, limit, observed = parse_gas(rec[variable], variable)
            rec[f'{variable}_censored'] = censored
            rec[f'{variable}_limit'] = limit
            rec[f'{variable}_value'] = observed


def design_matrix(
    records: list[dict[str, Any]],
    include_round: bool = True,
    include_type: bool = True,
    interaction: bool = False,
    extras: list[tuple[str, Any]] | None = None,
) -> tuple[np.ndarray, list[str]]:
    names = ['Intercept']
    if include_round:
        names += ['Round2', 'Round3', 'Round4']
    if include_type:
        names += ['TypeI', 'TypeL', 'TypeU']
    if interaction and include_round and include_type:
        names += [f'Round{round_id}:Type{site_type}' for round_id in (2, 3, 4) for site_type in ('I', 'L', 'U')]
    if extras:
        names += [name for name, _ in extras]

    matrix: list[list[float]] = []
    for rec in records:
        row = [1.0]
        if include_round:
            row += [float(rec['Round'] == round_id) for round_id in (2, 3, 4)]
        if include_type:
            row += [float(rec['Type'] == site_type) for site_type in ('I', 'L', 'U')]
        if interaction and include_round and include_type:
            row += [
                float(rec['Round'] == round_id and rec['Type'] == site_type)
                for round_id in (2, 3, 4)
                for site_type in ('I', 'L', 'U')
            ]
        if extras:
            row += [float(function(rec)) for _, function in extras]
        matrix.append(row)
    return np.asarray(matrix, dtype=float), names


def fit_random_intercept(
    y: np.ndarray,
    x: np.ndarray,
    groups: list[str],
    reml: bool = False,
) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    group_array = np.asarray(groups)
    unique_groups = list(dict.fromkeys(groups))
    indices = {group: np.where(group_array == group)[0] for group in unique_groups}

    def v_inverse_apply(vector: np.ndarray, site_variance: float, residual_variance: float) -> np.ndarray:
        vector = np.asarray(vector, dtype=float)
        output = np.empty_like(vector, dtype=float)
        for idx in indices.values():
            block = vector[idx]
            m = len(idx)
            output[idx] = (
                block / residual_variance
                - site_variance
                / (residual_variance * (residual_variance + m * site_variance))
                * np.sum(block)
            )
        return output

    def log_determinant(site_variance: float, residual_variance: float) -> float:
        return float(
            sum(
                (len(idx) - 1) * math.log(residual_variance)
                + math.log(residual_variance + len(idx) * site_variance)
                for idx in indices.values()
            )
        )

    def beta_and_covariance(site_variance: float, residual_variance: float) -> tuple[np.ndarray, np.ndarray]:
        vinv_x = np.column_stack(
            [v_inverse_apply(x[:, column], site_variance, residual_variance) for column in range(x.shape[1])]
        )
        information = x.T @ vinv_x
        beta = np.linalg.solve(
            information,
            x.T @ v_inverse_apply(y, site_variance, residual_variance),
        )
        covariance = np.linalg.inv(information)
        return beta, covariance

    def negative_log_likelihood(theta: np.ndarray) -> float:
        site_variance, residual_variance = np.exp(theta)
        try:
            beta, covariance = beta_and_covariance(site_variance, residual_variance)
        except np.linalg.LinAlgError:
            return 1e50
        residual = y - x @ beta
        quadratic = float(residual @ v_inverse_apply(residual, site_variance, residual_variance))
        logdet = log_determinant(site_variance, residual_variance)
        n = len(y)
        p = x.shape[1]
        if reml:
            sign, fixed_logdet = np.linalg.slogdet(np.linalg.inv(covariance))
            if sign <= 0:
                return 1e50
            return 0.5 * (logdet + fixed_logdet + quadratic + (n - p) * math.log(2 * math.pi))
        return 0.5 * (logdet + quadratic + n * math.log(2 * math.pi))

    variance = float(np.var(y, ddof=1))
    starts = [
        (math.log(max(variance * 0.25, 1e-8)), math.log(max(variance * 0.75, 1e-8))),
        (math.log(max(variance * 0.05, 1e-8)), math.log(max(variance * 0.95, 1e-8))),
        (math.log(max(variance * 0.50, 1e-8)), math.log(max(variance * 0.50, 1e-8))),
    ]
    candidates = [
        optimize.minimize(
            negative_log_likelihood,
            start,
            method='L-BFGS-B',
            bounds=[(-20, 10), (-20, 10)],
            options={'maxiter': 2500},
        )
        for start in starts
    ]
    best = min(candidates, key=lambda result: result.fun)
    site_variance, residual_variance = np.exp(best.x)
    beta, covariance = beta_and_covariance(site_variance, residual_variance)
    return {
        'beta': beta,
        'cov': covariance,
        'se': np.sqrt(np.diag(covariance)),
        'llf': -float(best.fun),
        'nll': float(best.fun),
        'site_variance': float(site_variance),
        'residual_variance': float(residual_variance),
        'indices': indices,
        'v_inverse_apply': v_inverse_apply,
        'x': x,
        'y': y,
        'success': bool(best.success),
        'message': str(best.message),
        'aic': float(2 * (x.shape[1] + 2) + 2 * best.fun),
    }


def cluster_robust_covariance(fit: dict[str, Any]) -> np.ndarray:
    x = fit['x']
    y = fit['y']
    beta = fit['beta']
    site_variance = fit['site_variance']
    residual_variance = fit['residual_variance']
    indices = fit['indices']
    v_inverse_apply = fit['v_inverse_apply']
    residual = y - x @ beta
    bread = fit['cov']
    meat = np.zeros((x.shape[1], x.shape[1]))
    n = len(y)
    all_indices = np.arange(n)
    for idx in indices.values():
        block_vector = np.zeros(n)
        block_vector[idx] = residual[idx]
        transformed = v_inverse_apply(block_vector, site_variance, residual_variance)[idx]
        score = x[idx, :].T @ transformed
        meat += np.outer(score, score)
    group_count = len(indices)
    parameter_count = x.shape[1]
    correction = (group_count / (group_count - 1)) * ((n - 1) / (n - parameter_count))
    return bread @ meat @ bread * correction


def censored_lognormal_fit(
    x: np.ndarray,
    censored: np.ndarray,
    limits: np.ndarray,
    observations: np.ndarray,
    groups: list[str],
) -> dict[str, Any]:
    def loglik_and_scores(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        beta = theta[:-1]
        log_sigma = theta[-1]
        sigma = math.exp(log_sigma)
        mu = x @ beta
        n = len(mu)
        loglik = np.empty(n)
        scores = np.empty((n, len(theta)))
        uncensored = ~censored
        if np.any(uncensored):
            standardized = (np.log(observations[uncensored]) - mu[uncensored]) / sigma
            loglik[uncensored] = (
                -np.log(observations[uncensored])
                - log_sigma
                - 0.5 * math.log(2 * math.pi)
                - 0.5 * standardized**2
            )
            scores[uncensored, :-1] = x[uncensored, :] * (standardized / sigma)[:, None]
            scores[uncensored, -1] = -1 + standardized**2
        if np.any(censored):
            z = (np.log(limits[censored]) - mu[censored]) / sigma
            logcdf = stats.norm.logcdf(z)
            inverse_mills = np.exp(stats.norm.logpdf(z) - logcdf)
            loglik[censored] = logcdf
            scores[censored, :-1] = x[censored, :] * (-inverse_mills / sigma)[:, None]
            scores[censored, -1] = -inverse_mills * z
        return loglik, scores

    imputed = np.where(censored, limits / 2, observations)
    beta_start = np.linalg.lstsq(x, np.log(imputed), rcond=None)[0]
    residual_start = np.log(imputed) - x @ beta_start
    log_sigma_start = math.log(max(float(np.std(residual_start)), 0.3))

    def objective(theta: np.ndarray) -> float:
        return -float(np.sum(loglik_and_scores(theta)[0]))

    def gradient(theta: np.ndarray) -> np.ndarray:
        return -np.sum(loglik_and_scores(theta)[1], axis=0)

    first = optimize.minimize(
        objective,
        np.r_[beta_start, log_sigma_start],
        jac=gradient,
        method='BFGS',
        options={'maxiter': 5000, 'gtol': 1e-9},
    )
    theta = first.x
    p = len(theta)
    hessian = np.zeros((p, p))
    for column in range(p):
        step = 1e-5 * (1 + abs(theta[column]))
        upper = theta.copy()
        lower = theta.copy()
        upper[column] += step
        lower[column] -= step
        hessian[:, column] = (gradient(upper) - gradient(lower)) / (2 * step)
    hessian = (hessian + hessian.T) / 2
    bread = np.linalg.inv(hessian)
    loglik, scores = loglik_and_scores(theta)
    group_array = np.asarray(groups)
    meat = np.zeros((p, p))
    for group in dict.fromkeys(groups):
        cluster_score = np.sum(scores[group_array == group, :], axis=0)
        meat += np.outer(cluster_score, cluster_score)
    group_count = len(set(groups))
    n = len(groups)
    correction = (group_count / (group_count - 1)) * ((n - 1) / (n - p))
    robust_covariance = bread @ meat @ bread * correction
    return {
        'theta': theta,
        'beta': theta[:-1],
        'sigma': float(math.exp(theta[-1])),
        'llf': float(np.sum(loglik)),
        'cov': bread,
        'robust_cov': robust_covariance,
        'gradient_norm': float(np.linalg.norm(np.sum(scores, axis=0))),
        'success': bool(np.linalg.norm(np.sum(scores, axis=0)) < 1e-5),
        'optimizer_message': str(first.message),
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return center - half_width, center + half_width


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.zeros(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def descriptive_summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        'n': int(len(array)),
        'mean': float(np.mean(array)),
        'sd': float(np.std(array, ddof=1)),
        'median': float(np.median(array)),
        'q1': float(np.quantile(array, 0.25)),
        'q3': float(np.quantile(array, 0.75)),
        'min': float(np.min(array)),
        'max': float(np.max(array)),
    }


def likelihood_ratio_test(full: dict[str, Any], reduced: dict[str, Any], df: int) -> dict[str, float | int]:
    statistic = 2 * (full['llf'] - reduced['llf'])
    return {'LR': float(statistic), 'df': df, 'p': float(stats.chi2.sf(statistic, df))}


def fixed_effect_rows(
    fit: dict[str, Any],
    covariance: np.ndarray,
    names: list[str],
    scale: str,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for index, name in enumerate(names[1:], start=1):
        estimate = float(fit['beta'][index])
        se = float(math.sqrt(covariance[index, index]))
        lower = estimate - 1.96 * se
        upper = estimate + 1.96 * se
        p_value = float(2 * stats.norm.sf(abs(estimate / se)))
        if scale == 'ratio':
            effect, lower_effect, upper_effect = math.exp(estimate), math.exp(lower), math.exp(upper)
        else:
            effect, lower_effect, upper_effect = estimate, lower, upper
        rows.append(
            {
                'Term': name,
                'Estimate': float(effect),
                'CI_low': float(lower_effect),
                'CI_high': float(upper_effect),
                'p': p_value,
                'linear_estimate': estimate,
                'SE': se,
            }
        )
    return rows


def estimated_marginal_means(
    fit: dict[str, Any],
    covariance: np.ndarray,
    scale: str,
) -> dict[str, list[dict[str, float | int | str]]]:
    output: dict[str, list[dict[str, float | int | str]]] = {'Round': [], 'Type': []}
    for round_id in (1, 2, 3, 4):
        contrast = np.zeros(7)
        contrast[0] = 1
        if round_id in (2, 3, 4):
            contrast[round_id - 1] = 1
        contrast[4:7] = 0.25
        estimate = float(contrast @ fit['beta'])
        se = float(math.sqrt(contrast @ covariance @ contrast))
        lower, upper = estimate - 1.96 * se, estimate + 1.96 * se
        if scale == 'exp':
            estimate, lower, upper = math.exp(estimate), math.exp(lower), math.exp(upper)
        output['Round'].append(
            {'Round': round_id, 'Estimate': float(estimate), 'CI_low': float(lower), 'CI_high': float(upper)}
        )
    for site_type in ('T', 'I', 'L', 'U'):
        contrast = np.zeros(7)
        contrast[0] = 1
        contrast[1:4] = 0.25
        if site_type in ('I', 'L', 'U'):
            contrast[{'I': 4, 'L': 5, 'U': 6}[site_type]] = 1
        estimate = float(contrast @ fit['beta'])
        se = float(math.sqrt(contrast @ covariance @ contrast))
        lower, upper = estimate - 1.96 * se, estimate + 1.96 * se
        if scale == 'exp':
            estimate, lower, upper = math.exp(estimate), math.exp(lower), math.exp(upper)
        output['Type'].append(
            {'Type': site_type, 'Estimate': float(estimate), 'CI_low': float(lower), 'CI_high': float(upper)}
        )
    return output


def build_analysis() -> dict[str, Any]:
    records = load_records()
    add_censor_fields(records)
    groups = [record['Point'] for record in records]
    site_order = sorted(set(groups), key=lambda value: (value[0], int(value[1:])))

    x_additive, names = design_matrix(records)
    x_interaction, _ = design_matrix(records, interaction=True)
    x_no_round, _ = design_matrix(records, include_round=False, include_type=True)
    x_no_type, _ = design_matrix(records, include_round=True, include_type=False)
    y_tsp = np.log([record['TSP'] for record in records])
    y_noise = np.asarray([record['Noise'] for record in records], dtype=float)

    tsp_additive = fit_random_intercept(y_tsp, x_additive, groups, reml=False)
    tsp_interaction = fit_random_intercept(y_tsp, x_interaction, groups, reml=False)
    noise_additive = fit_random_intercept(y_noise, x_additive, groups, reml=False)
    noise_interaction = fit_random_intercept(y_noise, x_interaction, groups, reml=False)

    global_tests = {
        'TSP_round': likelihood_ratio_test(
            tsp_additive,
            fit_random_intercept(y_tsp, x_no_round, groups, reml=False),
            3,
        ),
        'TSP_type': likelihood_ratio_test(
            tsp_additive,
            fit_random_intercept(y_tsp, x_no_type, groups, reml=False),
            3,
        ),
        'Noise_round': likelihood_ratio_test(
            noise_additive,
            fit_random_intercept(y_noise, x_no_round, groups, reml=False),
            3,
        ),
        'Noise_type': likelihood_ratio_test(
            noise_additive,
            fit_random_intercept(y_noise, x_no_type, groups, reml=False),
            3,
        ),
        'TSP_interaction': likelihood_ratio_test(tsp_interaction, tsp_additive, 9),
        'Noise_interaction': likelihood_ratio_test(noise_interaction, noise_additive, 9),
    }
    global_tests['TSP_interaction'].update(
        {'AIC_additive': tsp_additive['aic'], 'AIC_interaction': tsp_interaction['aic']}
    )
    global_tests['Noise_interaction'].update(
        {'AIC_additive': noise_additive['aic'], 'AIC_interaction': noise_interaction['aic']}
    )

    tsp_robust = cluster_robust_covariance(tsp_additive)
    noise_robust = cluster_robust_covariance(noise_additive)
    model_effects = {
        'TSP_model_based': fixed_effect_rows(tsp_additive, tsp_additive['cov'], names, 'ratio'),
        'TSP_cluster_robust': fixed_effect_rows(tsp_additive, tsp_robust, names, 'ratio'),
        'Noise_model_based': fixed_effect_rows(noise_additive, noise_additive['cov'], names, 'difference'),
        'Noise_cluster_robust': fixed_effect_rows(noise_additive, noise_robust, names, 'difference'),
    }
    emms = {
        'TSP_model_based': estimated_marginal_means(tsp_additive, tsp_additive['cov'], 'exp'),
        'TSP_cluster_robust': estimated_marginal_means(tsp_additive, tsp_robust, 'exp'),
        'Noise_model_based': estimated_marginal_means(noise_additive, noise_additive['cov'], 'linear'),
        'Noise_cluster_robust': estimated_marginal_means(noise_additive, noise_robust, 'linear'),
    }

    descriptive: dict[str, list[dict[str, Any]]] = {'Round': [], 'Type': [], 'RoundType': []}
    for round_id in (1, 2, 3, 4):
        subset = [record for record in records if record['Round'] == round_id]
        descriptive['Round'].append(
            {
                'Round': round_id,
                'TSP': descriptive_summary([record['TSP'] for record in subset]),
                'Noise': descriptive_summary([record['Noise'] for record in subset]),
            }
        )
    for site_type in ('T', 'I', 'L', 'U'):
        subset = [record for record in records if record['Type'] == site_type]
        descriptive['Type'].append(
            {
                'Type': site_type,
                'TSP': descriptive_summary([record['TSP'] for record in subset]),
                'Noise': descriptive_summary([record['Noise'] for record in subset]),
            }
        )
    for round_id in (1, 2, 3, 4):
        for site_type in ('T', 'I', 'L', 'U'):
            subset = [
                record
                for record in records
                if record['Round'] == round_id and record['Type'] == site_type
            ]
            descriptive['RoundType'].append(
                {
                    'Round': round_id,
                    'Type': site_type,
                    'TSP': descriptive_summary([record['TSP'] for record in subset]),
                    'Noise': descriptive_summary([record['Noise'] for record in subset]),
                }
            )

    detection_summary: list[dict[str, Any]] = []
    detection_tests: dict[str, Any] = {}
    for variable in ('NO2', 'SO2'):
        matrix = np.zeros((len(site_order), 4), dtype=int)
        for site_index, site in enumerate(site_order):
            for round_index, round_id in enumerate((1, 2, 3, 4)):
                record = next(
                    item
                    for item in records
                    if item['Point'] == site and item['Round'] == round_id
                )
                matrix[site_index, round_index] = int(not record[f'{variable}_censored'])
        for round_index, round_id in enumerate((1, 2, 3, 4)):
            detected = int(np.sum(matrix[:, round_index]))
            lower, upper = wilson_interval(detected, len(site_order))
            quantified = [
                record[f'{variable}_value']
                for record in records
                if record['Round'] == round_id and not record[f'{variable}_censored']
            ]
            detection_summary.append(
                {
                    'Pollutant': variable,
                    'Round': round_id,
                    'Detected_n': detected,
                    'Total_n': len(site_order),
                    'Detection_pct': 100 * detected / len(site_order),
                    'CI_low_pct': 100 * lower,
                    'CI_high_pct': 100 * upper,
                    'Quantified_median': float(np.median(quantified)) if quantified else None,
                    'Quantified_min': float(np.min(quantified)) if quantified else None,
                    'Quantified_max': float(np.max(quantified)) if quantified else None,
                }
            )
        column_totals = np.sum(matrix, axis=0)
        row_totals = np.sum(matrix, axis=1)
        total = np.sum(matrix)
        k_rounds = 4
        cochran_q = (
            k_rounds
            * (k_rounds - 1)
            * (np.sum(column_totals**2) - total**2 / k_rounds)
            / (k_rounds * total - np.sum(row_totals**2))
        )
        pairs: list[dict[str, Any]] = []
        p_values: list[float] = []
        for first_round in range(4):
            for second_round in range(first_round + 1, 4):
                first_detected_only = int(
                    np.sum((matrix[:, first_round] == 1) & (matrix[:, second_round] == 0))
                )
                second_detected_only = int(
                    np.sum((matrix[:, first_round] == 0) & (matrix[:, second_round] == 1))
                )
                discordant = first_detected_only + second_detected_only
                raw_p = (
                    1.0
                    if discordant == 0
                    else min(
                        1.0,
                        2
                        * stats.binom.cdf(
                            min(first_detected_only, second_detected_only),
                            discordant,
                            0.5,
                        ),
                    )
                )
                pairs.append(
                    {
                        'Round_a': first_round + 1,
                        'Round_b': second_round + 1,
                        'a_detect_b_not': first_detected_only,
                        'a_not_b_detect': second_detected_only,
                        'p_raw': float(raw_p),
                    }
                )
                p_values.append(float(raw_p))
        for pair, adjusted_p in zip(pairs, holm_adjust(p_values)):
            pair['p_Holm'] = float(adjusted_p)
        detection_tests[variable] = {
            'Cochran_Q': float(cochran_q),
            'df': 3,
            'p': float(stats.chi2.sf(cochran_q, 3)),
            'Pairwise_McNemar': pairs,
        }

    no2_censored = np.asarray([record['NO2_censored'] for record in records], dtype=bool)
    no2_limits = np.asarray(
        [record['NO2_limit'] if record['NO2_censored'] else np.nan for record in records],
        dtype=float,
    )
    no2_observations = np.asarray(
        [record['NO2_value'] if not record['NO2_censored'] else np.nan for record in records],
        dtype=float,
    )
    no2_fit = censored_lognormal_fit(
        x_additive,
        no2_censored,
        no2_limits,
        no2_observations,
        groups,
    )
    no2_robust_se = np.sqrt(np.diag(no2_fit['robust_cov']))
    no2_effects: list[dict[str, Any]] = []
    for index, name in enumerate(names[1:], start=1):
        estimate = float(no2_fit['beta'][index])
        se = float(no2_robust_se[index])
        no2_effects.append(
            {
                'Term': name,
                'Median_ratio': math.exp(estimate),
                'CI_low': math.exp(estimate - 1.96 * se),
                'CI_high': math.exp(estimate + 1.96 * se),
                'p': float(2 * stats.norm.sf(abs(estimate / se))),
            }
        )
    no2_global: dict[str, Any] = {}
    for label, indices in (('Round', [1, 2, 3]), ('Type', [4, 5, 6])):
        beta = no2_fit['beta'][indices]
        covariance = no2_fit['robust_cov'][np.ix_(indices, indices)]
        statistic = float(beta @ np.linalg.inv(covariance) @ beta)
        no2_global[label] = {
            'Wald_chi2': statistic,
            'df': len(indices),
            'p': float(stats.chi2.sf(statistic, len(indices))),
        }

    site_noise_means = {
        site: float(np.mean([record['Noise'] for record in records if record['Point'] == site]))
        for site in site_order
    }
    grand_site_mean = float(np.mean(list(site_noise_means.values())))
    for record in records:
        record['Noise_site_mean'] = site_noise_means[record['Point']]
        record['Noise_between'] = site_noise_means[record['Point']] - grand_site_mean
        record['Noise_within'] = record['Noise'] - site_noise_means[record['Point']]
    x_within_between, within_between_names = design_matrix(
        records,
        extras=[
            ('Noise_between', lambda record: record['Noise_between']),
            ('Noise_within', lambda record: record['Noise_within']),
        ],
    )
    within_between_fit = fit_random_intercept(y_tsp, x_within_between, groups, reml=False)
    within_between_robust = cluster_robust_covariance(within_between_fit)
    cooccurrence: dict[str, Any] = {}
    for term in ('Noise_between', 'Noise_within'):
        index = within_between_names.index(term)
        estimate = float(within_between_fit['beta'][index])
        se = float(math.sqrt(within_between_robust[index, index]))
        cooccurrence[term] = {
            'beta_per_dB': estimate,
            'SE_cluster': se,
            'p': float(2 * stats.norm.sf(abs(estimate / se))),
            'Percent_change_per_5dB': 100 * (math.exp(5 * estimate) - 1),
            'CI_low_pct': 100 * (math.exp(5 * (estimate - 1.96 * se)) - 1),
            'CI_high_pct': 100 * (math.exp(5 * (estimate + 1.96 * se)) - 1),
        }

    round_upper_quartiles: dict[str, dict[str, float]] = {}
    for round_id in (1, 2, 3, 4):
        subset = [record for record in records if record['Round'] == round_id]
        round_upper_quartiles[str(round_id)] = {
            'TSP': float(np.quantile([record['TSP'] for record in subset], 0.75)),
            'Noise': float(np.quantile([record['Noise'] for record in subset], 0.75)),
        }
    priority_sites: list[dict[str, Any]] = []
    tsp_medians: list[float] = []
    noise_medians: list[float] = []
    for site in site_order:
        subset = sorted(
            [record for record in records if record['Point'] == site],
            key=lambda record: record['Round'],
        )
        tsp_median = float(np.median([record['TSP'] for record in subset]))
        noise_median = float(np.median([record['Noise'] for record in subset]))
        tsp_count = sum(
            record['TSP'] >= round_upper_quartiles[str(record['Round'])]['TSP']
            for record in subset
        )
        noise_count = sum(
            record['Noise'] >= round_upper_quartiles[str(record['Round'])]['Noise']
            for record in subset
        )
        priority_sites.append(
            {
                'Point': site,
                'Type': site[0],
                'TSP_median': tsp_median,
                'Noise_median': noise_median,
                'TSP_upperQ_rounds': int(tsp_count),
                'Noise_upperQ_rounds': int(noise_count),
            }
        )
        tsp_medians.append(tsp_median)
        noise_medians.append(noise_median)
    tsp_percentiles = (stats.rankdata(tsp_medians, method='average') - 1) / (len(tsp_medians) - 1)
    noise_percentiles = (stats.rankdata(noise_medians, method='average') - 1) / (len(noise_medians) - 1)
    for row, tsp_percentile, noise_percentile in zip(
        priority_sites,
        tsp_percentiles,
        noise_percentiles,
    ):
        row['TSP_percentile'] = float(tsp_percentile)
        row['Noise_percentile'] = float(noise_percentile)
        row['Composite_percentile'] = float((tsp_percentile + noise_percentile) / 2)
        if row['TSP_upperQ_rounds'] >= 2 and row['Noise_upperQ_rounds'] >= 2:
            row['Priority_class'] = 'Joint TSP-sound'
        elif row['TSP_upperQ_rounds'] >= 2:
            row['Priority_class'] = 'TSP-dominant'
        elif row['Noise_upperQ_rounds'] >= 2:
            row['Priority_class'] = 'Sound-dominant'
        else:
            row['Priority_class'] = 'Not persistent'
    priority_sites.sort(key=lambda row: row['Composite_percentile'], reverse=True)

    cleaned_data: list[dict[str, Any]] = []
    for record in sorted(
        records,
        key=lambda item: (item['Type'], int(item['Point'][1:]), item['Round']),
    ):
        cleaned_data.append(
            {
                'Point': record['Point'],
                'Type': record['Type'],
                'Round': record['Round'],
                'SO2_reported': record['SO2'],
                'SO2_censored': bool(record['SO2_censored']),
                'SO2_censor_limit': record['SO2_limit'],
                'SO2_quantified': record['SO2_value'],
                'NO2_reported': record['NO2'],
                'NO2_censored': bool(record['NO2_censored']),
                'NO2_censor_limit': record['NO2_limit'],
                'NO2_quantified': record['NO2_value'],
                'TSP': record['TSP'],
                'Noise': record['Noise'],
                'Noise_site_mean': record['Noise_site_mean'],
                'Noise_between_centered': record['Noise_between'],
                'Noise_within': record['Noise_within'],
            }
        )

    return {
        'metadata': {
            'n_observations': 92,
            'n_sites': 23,
            'rounds': [1, 2, 3, 4],
            'site_counts': {'T': 3, 'I': 11, 'L': 3, 'U': 6},
            'type_labels': TYPE_LABELS,
            'gas_convention': (
                'ND and non-positive numeric values were treated as left-censored at the routine LOQ '
                '(SO2 43; NO2 17 micrograms per normal cubic metre); explicit <x records used x as '
                'the observation-specific censoring limit.'
            ),
        },
        'cleaned_data': cleaned_data,
        'descriptive': descriptive,
        'global_tests': global_tests,
        'model_effects': model_effects,
        'emms': emms,
        'model_variance': {
            'TSP': {
                'site_variance': tsp_additive['site_variance'],
                'residual_variance': tsp_additive['residual_variance'],
                'ICC': tsp_additive['site_variance']
                / (tsp_additive['site_variance'] + tsp_additive['residual_variance']),
            },
            'Noise': {
                'site_variance': noise_additive['site_variance'],
                'residual_variance': noise_additive['residual_variance'],
                'ICC': noise_additive['site_variance']
                / (noise_additive['site_variance'] + noise_additive['residual_variance']),
            },
        },
        'detection_summary': detection_summary,
        'detection_tests': detection_tests,
        'NO2_censored_model': {
            'sigma_log': no2_fit['sigma'],
            'global': no2_global,
            'effects': no2_effects,
            'detected_n': int(np.sum(~no2_censored)),
            'censored_n': int(np.sum(no2_censored)),
            'gradient_norm': no2_fit['gradient_norm'],
        },
        'cooccurrence': cooccurrence,
        'round_upper_quartile_thresholds': round_upper_quartiles,
        'priority_sites': priority_sites,
    }


if __name__ == '__main__':
    analysis = build_analysis()
    OUTPUT_JSON.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'output': str(OUTPUT_JSON),
        'size': OUTPUT_JSON.stat().st_size,
        'global_tests': analysis['global_tests'],
        'cooccurrence': analysis['cooccurrence'],
        'no2_global': analysis['NO2_censored_model']['global'],
    }, indent=2))
