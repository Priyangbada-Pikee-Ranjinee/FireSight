"""Frame-level, event-level and OOD metrics shared by classical and CNN evaluation."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support, accuracy_score

STEP_S = 0.2   # evaluation sampled every 2nd frame @10 fps


def smooth_alarm(p, tau_on=0.6, tau_off=0.4, k=3, n=5):
    """k-of-n voting on p>tau_on, then hysteresis: alarm stays on until p<tau_off for n steps."""
    p = np.asarray(p); hits = (p > tau_on).astype(int); out = np.zeros(len(p), bool); on = False; low = 0
    for i in range(len(p)):
        win = hits[max(0, i - n + 1):i + 1].sum()
        if not on and win >= k: on = True; low = 0
        elif on:
            low = low + 1 if p[i] < tau_off else 0
            if low >= n: on = False
        out[i] = on
    return out


def frame_metrics(y, p, th):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p > th, average='binary', zero_division=0)
    return dict(acc=accuracy_score(y, p > th), precision=pr, recall=rc, f1=f1,
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
                ap=average_precision_score(y, p) if len(set(y)) > 1 else np.nan)


def event_metrics(per_video, smooth_kw):
    """per_video: dict vid -> (y, p).  Returns detection delay on fire videos, FA/h on negatives."""
    delays, missed, fa_events, neg_hours, alarm_frac_pos = [], 0, 0, 0.0, []
    for vid, (y, p) in per_video.items():
        a = smooth_alarm(p, **smooth_kw)
        if y.mean() > 0.3:   # fire video
            first = np.argmax(y > 0); hit = np.where(a[first:])[0]
            if len(hit): delays.append(hit[0] * STEP_S)
            else: missed += 1
            alarm_frac_pos.append(a[y > 0].mean())
        else:
            onsets = np.sum(a[1:] & ~a[:-1]) + int(a[0]); fa_events += onsets; neg_hours += len(y) * STEP_S / 3600
    return dict(mean_delay_s=float(np.mean(delays)) if delays else np.nan, missed_videos=missed,
                fire_frame_recall_smoothed=float(np.mean(alarm_frac_pos)) if alarm_frac_pos else np.nan,
                fa_per_hour=fa_events / max(neg_hours, 1e-9), fa_events=int(fa_events), neg_hours=neg_hours)


def ood_metrics(per_clip, kinds, smooth_kw, gate=None):
    """Clip alarm rate (any alarm during clip) and frame alarm rate per OOD kind."""
    res = {}
    for kind in sorted(set(kinds.values())):
        clips = [c for c in per_clip if kinds[c] == kind]; anyA, fr = [], []
        for c in clips:
            p = per_clip[c][1].copy()
            if gate is not None: p = np.where(gate[c], p, 0.0)
            a = smooth_alarm(p, **smooth_kw); anyA.append(a.any()); fr.append(a.mean())
        res[kind] = dict(clips=len(clips), clip_alarm_rate=float(np.mean(anyA)), frame_alarm_rate=float(np.mean(fr)))
    return res


def tune_smoothing(per_video_val, grid=None):
    """Pick (tau_on,tau_off,k,n) maximising smoothed recall - 0.05*FA/h on validation videos."""
    best, bk = -1e9, None
    for tau_on in [0.5, 0.6, 0.7, 0.8, 0.9]:
        for k, n in [(2, 3), (3, 5), (4, 5), (5, 8)]:
            kw = dict(tau_on=tau_on, tau_off=tau_on - 0.2, k=k, n=n)
            e = event_metrics(per_video_val, kw)
            s = e['fire_frame_recall_smoothed'] - 0.01 * e['fa_per_hour'] - 0.02 * e['mean_delay_s'] - 0.5 * e['missed_videos']
            if s > best: best, bk = s, kw
    return bk
