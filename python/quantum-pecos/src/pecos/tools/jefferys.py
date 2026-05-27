from scipy import stats
import math
from decimal import Decimal

def jeffreys_est(num_trials, num_detections, confidence=0.95, prior_a=0.5, prior_b=0.5, verbose=False):
    post_a = prior_a + num_detections
    post_b = prior_b + (num_trials - num_detections)

    posterior = stats.beta(post_a, post_b)

    alpha = 1 - confidence
    lower = posterior.ppf(alpha / 2)
    upper = posterior.ppf(1 - alpha /2)
    median = posterior.ppf(0.5)

    if verbose:
        print(f"median: {median}, lower: {lower}, upper: {upper}")


    upper_delta = upper - median
    lower_delta = median - lower

    sig_upper = decimal_place_from_value(upper_delta) if upper_delta > 0 else 1
    sig_lower = decimal_place_from_value(lower_delta) if lower_delta > 0 else 1
    sig = max(sig_upper, sig_lower)

    if verbose:
        print(f"sig: {sig}")

    lower_r = round_decimal(lower, sig)
    upper_r = round_decimal(upper, sig)
    median_r = round_decimal(median, sig)

    upper_delta_r = round_decimal(upper_delta, sig)
    lower_delta_r = round_decimal(lower_delta, sig)

    latex = format_latex(median_r, upper_delta_r, lower_delta_r, sig)

    return latex

def decimal_place_from_value(val):
    if val <= 0:
        return 1
    return math.ceil(abs(math.log10(val)))

def round_decimal(x, sig):
    if x == 0:
        return Decimal("0")
    return round(Decimal(str(x)), sig)

def format_latex(median, upper_delta, lower_delta, dp):
    median_f = float(median)
    upper_f = float(upper_delta)
    lower_f = float(lower_delta)

    if median_f <= 0:
        upper_total = upper_f
        exponent = math.floor(math.log10(abs(upper_total)))
        scale = 10**exponent
        u_scaled = upper_total / scale
        return f"$< {u_scaled:.1f} \\times 10^{{{exponent}}}$"
    
    exponent = math.floor(math.log10(abs(median_f + upper_f)))
    scale = 10**exponent

    m = median_f / scale
    u = upper_f / scale
    lo = lower_f / scale

    delta_min = min(u, lo) if lo > 0 else u
    if delta_min >= 1:
        frac_digits = 0
    else:
        frac_digits = max(0, -math.floor(math.log10(delta_min)) + 1)


    def min_frac_needed(v):
        s = f"{v:.{frac_digits}f}"
        if "." not in s:
            return 0
        stripped = s.rstrip("0")
        if stripped.endswith("."):
            return 0
        return len(stripped.split(".")[1])

    actual_frac = max(min_frac_needed(m), min_frac_needed(u), min_frac_needed(lo))

    def fmt(v):
        if actual_frac == 0:
            return f"{v:.0f}"
        return f"{v:.{actual_frac}f}"

    m_str = fmt(m)
    u_str = fmt(u)
    lo_str = fmt(lo)

    if exponent == 0:
        return f"${m_str}^{{+{u_str}}}_{{-{lo_str}}}$"
    else:
        return f"${m_str}^{{+{u_str}}}_{{-{lo_str}}} \\times 10^{{{exponent}}}$"

    

