"""Fairness metrics."""

def disparate_impact_ratio(unprivileged_pass_rate: float, privileged_pass_rate: float) -> float:
    """Calculates 80% rule ratio (Disparate Impact).
    
    Args:
        unprivileged_pass_rate: Pass rate for the unprivileged group.
        privileged_pass_rate: Pass rate for the privileged group.
        
    Returns:
        The disparate impact ratio.
    """
    if privileged_pass_rate == 0:
        if unprivileged_pass_rate == 0:
            return 1.0
        return 0.0
    return unprivileged_pass_rate / privileged_pass_rate

def demographic_parity_difference(unprivileged_pass_rate: float, privileged_pass_rate: float) -> float:
    """Calculates the difference between pass rates.
    
    Args:
        unprivileged_pass_rate: Pass rate for the unprivileged group.
        privileged_pass_rate: Pass rate for the privileged group.
        
    Returns:
        The demographic parity difference.
    """
    return unprivileged_pass_rate - privileged_pass_rate

def equalized_odds_difference(tpr_unprivileged: float, tpr_privileged: float, fpr_unprivileged: float, fpr_privileged: float) -> float:
    """Calculates Equalized Odds Difference.
    
    Args:
        tpr_unprivileged: True positive rate for the unprivileged group.
        tpr_privileged: True positive rate for the privileged group.
        fpr_unprivileged: False positive rate for the unprivileged group.
        fpr_privileged: False positive rate for the privileged group.
        
    Returns:
        The equalized odds difference.
    """
    tpr_diff = tpr_unprivileged - tpr_privileged
    fpr_diff = fpr_unprivileged - fpr_privileged
    return max(abs(tpr_diff), abs(fpr_diff))

def average_odds_difference(tpr_unprivileged: float, tpr_privileged: float, fpr_unprivileged: float, fpr_privileged: float) -> float:
    """Calculates Average Odds Difference.
    
    Args:
        tpr_unprivileged: True positive rate for the unprivileged group.
        tpr_privileged: True positive rate for the privileged group.
        fpr_unprivileged: False positive rate for the unprivileged group.
        fpr_privileged: False positive rate for the privileged group.
        
    Returns:
        The average odds difference.
    """
    tpr_diff = tpr_unprivileged - tpr_privileged
    fpr_diff = fpr_unprivileged - fpr_privileged
    return (tpr_diff + fpr_diff) / 2.0
