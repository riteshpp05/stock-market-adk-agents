"""Read-only forward review. No network, trade or dispatch hooks."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from ..observation import summary


def review(path=Path("data/forward_paper.db")):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute("BEGIN")
        decisions=db.execute("SELECT ticker,day,result FROM scans WHERE state='done'").fetchall()
        pairs={(r["ticker"],r["day"]) for r in decisions}
        failures={(r[0],r[1]) for r in db.execute("SELECT ticker,day FROM scans WHERE state='dead'")}
        queue=dict(db.execute("SELECT state,count(*) FROM scans GROUP BY state"))
        reasons=Counter()
        times=[]
        for row in decisions:
            obj=json.loads(row["result"])
            reasons.update(obj["reasons"])
            if obj.get("recorded"):
                times.append(datetime.fromisoformat(obj["recorded"]))
        now=datetime.now(timezone.utc)
        days=(now-min(times)).days if times else 0
        books=[dict(r) for r in db.execute("""SELECT currency,state,count(*) positions,sum(pnl) realized
                    FROM holdings GROUP BY currency,state""")]
        return dict(as_of=now.isoformat(),elapsed_days=days,review_due=days>=14,
                    release="BLOCKED",queue=queue,unique_symbol_sessions=len(pairs),
                    recovered=len(failures & pairs),unresolved=sorted(failures-pairs),
                    latest_decision=max(times).isoformat() if times else None,
                    reasons=dict(reasons),books=books,direction=summary(db))


if __name__=="__main__":
    print(json.dumps(review(),indent=2))
