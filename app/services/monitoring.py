from typing import List, Optional, Tuple
from sqlalchemy.orm import Session
from app.db.models import Evaluation, DriftSnapshot
from app.metrics.calibration import full_calibration_report
from app.metrics.drift import detect_drift
from app.core.config import get_settings


class MonitoringService:
    def __init__(self, db: Session):
        self.db = db
        self.settings = get_settings()

    def get_calibration(self, batch_id: Optional[str] = None, use_hierarchy: bool = True) -> dict:
        q = self.db.query(Evaluation).filter(Evaluation.human_score.isnot(None))
        if batch_id:
            q = q.filter(Evaluation.batch_id == batch_id)
        rows = q.all()
        if not rows:
            return {"n_samples": 0, "message": "No human-labeled evaluations found"}

        # Keep each score with its own human label: rows without this kind of score are skipped as pairs.
        pairs = [(r.hierarchy_score if use_hierarchy else r.single_score, r.human_score) for r in rows]
        pairs = [(score, human) for score, human in pairs if score is not None]
        if not pairs:
            return {"n_samples": 0, "message": "No human-labeled evaluations have this kind of score"}
        preds, humans = zip(*pairs)
        return full_calibration_report(list(preds), list(humans))

    def compute_drift(
        self,
        current_batch_id: str,
        reference_batch_id: str,
        use_hierarchy: bool = True,
    ) -> dict:
        def scores(batch_id: str) -> List[Tuple[Tuple[str, str], float]]:
            rows = self.db.query(Evaluation).filter(Evaluation.batch_id == batch_id).all()
            out = []
            for r in rows:
                # Prefer the hierarchy score; fall back to the single-judge score so
                # batches scored without a hierarchy are still comparable.
                s = r.hierarchy_score if use_hierarchy and r.hierarchy_score is not None else r.single_score
                if s is not None:
                    out.append(((r.input_text, r.output_text), s))
            return out

        ref_rows, cur_rows = scores(reference_batch_id), scores(current_batch_id)
        ref, cur = [s for _, s in ref_rows], [s for _, s in cur_rows]
        by_answer = dict(cur_rows)
        pairs = [(s, by_answer[key]) for key, s in dict(ref_rows).items() if key in by_answer]
        report = detect_drift(
            ref,
            cur,
            psi_threshold=self.settings.psi_threshold,
            kl_threshold=self.settings.kl_threshold,
            pairs=pairs,
        )
        report["batch_id"] = current_batch_id
        report["reference_batch_id"] = reference_batch_id

        snap = DriftSnapshot(
            batch_id=current_batch_id,
            reference_batch_id=reference_batch_id,
            psi=report["psi"],
            kl_divergence=report["kl_divergence"],
            mean_score_shift=report["mean_score_shift"],
            n_samples=report["n_samples"],
            details=report,
        )
        self.db.add(snap)
        self.db.commit()
        return report

    def recent_stats(self, limit: int = 200) -> dict:
        rows = (
            self.db.query(Evaluation)
            .order_by(Evaluation.created_at.desc())
            .limit(limit)
            .all()
        )
        if not rows:
            return {"count": 0}

        hier = [r.hierarchy_score for r in rows if r.hierarchy_score is not None]
        single = [r.single_score for r in rows if r.single_score is not None]
        conf = [r.confidence for r in rows if r.confidence is not None]
        lat = [r.latency_ms for r in rows if r.latency_ms is not None]

        return {
            "count": len(rows),
            "mean_hierarchy_score": float(sum(hier) / len(hier)) if hier else None,
            "mean_single_score": float(sum(single) / len(single)) if single else None,
            "mean_confidence": float(sum(conf) / len(conf)) if conf else None,
            "mean_latency_ms": float(sum(lat) / len(lat)) if lat else None,
            "batches": list({r.batch_id for r in rows if r.batch_id}),
        }

    def list_batches(self) -> List[str]:
        rows = (
            self.db.query(Evaluation.batch_id)
            .filter(Evaluation.batch_id.isnot(None))
            .distinct()
            .all()
        )
        return [r[0] for r in rows]
