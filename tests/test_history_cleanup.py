from datetime import timedelta

from backend import main
from backend.database import Analysis, JobDescription, SessionLocal, User, utcnow


def test_history_cleanup_preserves_shared_and_foreign_jobs(monkeypatch):
    with SessionLocal() as db:
        user = User(id=76291)
        job = JobDescription(user_id=str(user.id), text="shared")
        other = JobDescription(user_id="76292", text="unrelated")
        db.add_all([job, other])
        db.flush()
        ids = job.id, other.id
        rows = [Analysis(user_id=str(user.id), job_description_id=job.id,
                         file_name="test", score=1) for _ in range(2)]
        db.add_all(rows)
        db.commit()
        main.delete_analysis(rows[0].id, db, user)
        assert db.get(JobDescription, ids[0]) is not None
        main.clear_history(db, user)
        assert db.get(JobDescription, ids[0]) is None
        assert db.get(JobDescription, ids[1]) is not None
        db.delete(other)
        db.commit()


def test_expired_job_removed(monkeypatch):
    with SessionLocal() as db:
        job = JobDescription(user_id="expired-test", text="example")
        db.add(job)
        db.flush()
        key = job.id
        db.add(Analysis(user_id=job.user_id, job_description_id=key, file_name="old",
                        score=0, created_at=utcnow() - timedelta(days=500)))
        db.commit()
    monkeypatch.setattr(main.settings, "retention_days", 400)
    main.purge_expired()
    with SessionLocal() as db:
        assert db.get(JobDescription, key) is None
