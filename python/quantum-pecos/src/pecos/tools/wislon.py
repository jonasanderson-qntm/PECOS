from decimal import Decimal
from scipy import stats
import math

def wilson_est(num_trials, num_detections, confidence=0.95):
    n = num_trials
    k = num_detections

    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha / 2)
    z2 = z**2

    p_hat = k/n

    # Wislon center (shrunk point estimate)
    center = (k + z2 / 2) / (n + z2)

    discriminant = z * math.sqrt((p_hat * (1 - p_hat) + z2 / (4 * n)) / n)
    denominator = 1 + z2 / n

    lower = (p_hat + z2 / (2 * n) - discriminant) / denominator
    upper = (p_hat + z2 / (2 * n) + discriminant) / denominator

    lower = max(0.0, lower)
    upper = min(1.0, upper)

    upper_delta = upper - p_hat
    lower_delta = p_hat - lower

    sig_upper = sig_from_value(upper_delta) if upper_delta > 0 else 1
    sig_lower = sig_from_value(lower_delta) if lower_delta > 0 else 1
    sig = max(sig_upper, sig_lower)

    lower_r = round_decimal(lower, sig)
    upper_r = round_decimal(upper, sig)
    p_hat_r = round_decimal(p_hat, sig)
    center_r = round_decimal(center, sig)
    upper_delta_r = upper_r - p_hat_r
    lower_delta_r = p_hat_r - lower_r

    if upper_delta_r < 0:
        upper_delta_r = Decimal("0")
    if lower_delta_r < 0:
        lower_delta_r = Decimal("0")

    if p_hat == 0:
        if float(upper_r) > 0:
            exponent = math.floor(math.log10(float(upper_r)))
            scale = 10**exponent
            u_scaled = float(upper_r) / scale
            if exponent == 0:
                latex = f"$< {u_scaled:.1f}$"
            else:
                latex = f"$< {u_scaled:.1f} \\times 10^{{{exponent}}}$"
        else:
            latex = "$0$"
    elif p_hat == 1:
        lower_val = float(lower_r)
        if lower_val > 0:
            if lower_val >= 0.1:
                gap = 1.0 - lower_val
                if gap > 0:
                    gap_sig = math.ceil(abs(math.log10(gap)))
                else:
                    gap_sig = 2
                latex = f"$> {lower_val:.{gap_sig}f}$"
            else:
                exponent = math.floor(math.log10(lower_val))
                scale = 10**exponent
                l_scaled = lower_val / scale
                latex = f"$> {l_scaled:.1f} \\times 10^{{{exponent}}}$"
        else:
            latex = "$1$"
    else:
        latex = format_latex(p_hat_r, upper_delta_r, lower_delta_r, sig)
    
    return latex

def sig_from_value(val):
    if val <= 0:
        return 1
    return math.ceil(abs(math.log10(val)))

def round_decimal(x, sig):
    if x == 0:
        return Decimal("0")
    return round(Decimal(str(x)), sig)

def format_latex(median, upper_delta, lower_delta, sig):
    median_f = float(median)
    upper_f = float(upper_delta)
    lower_f = float(lower_delta)

    if median_f <= 0:
        if upper_f <= 0:
            return "$0$"

        exponent = math.floor(math.log10(abs(upper_f)))
        scale = 10**exponent
        u_scaled = upper_f / scale
        return f"$< {u_scaled:.1f} \\times 10^{{{exponent}}}$"

    upper_bound = median_f + upper_f
    if upper_bound <= 0:
        upper_bound = median_f
    exponent = math.floor(math.log10(abs(upper_bound)))
    scale = 10**exponent

    m = median_f / scale
    u = upper_f / scale
    lo = lower_f / scale

    delta_min = min(u, lo) if lo > 0 else u
    if delta_min <= 0:
        frac_digits = 0
    elif delta_min >= 1:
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


