"""Prospective monitoring of individual planner decisions."""


class DecisionMonitor:
    def _init_monitor(self):
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS decision(
                id INTEGER PRIMARY KEY,
                state TEXT NOT NULL, goal TEXT NOT NULL, action TEXT NOT NULL,
                prediction TEXT NOT NULL, probability REAL NOT NULL,
                support INTEGER NOT NULL, actual TEXT, source TEXT,
                correction_of INTEGER UNIQUE REFERENCES decision(id),
                created TEXT DEFAULT CURRENT_TIMESTAMP, resolved TEXT
            );
            CREATE INDEX IF NOT EXISTS decision_history ON decision(state,goal,id);
        """)

    def assess(self, state, action, prediction):
        """Beta(1,1) posterior mean for this particular outcome vs all others."""
        hits, total = self.db.execute("""
            SELECT COALESCE(SUM(CASE WHEN d.label=? THEN e.count ELSE 0 END),0),
                   COALESCE(SUM(e.count),0)
            FROM edge e JOIN symbol d ON d.id=e.dst
            WHERE e.src=? AND e.action=?
        """, (prediction, self.lookup(state), self.lookup(action))).fetchone()
        return {"support": total, "hits": hits, "probability": (hits+1)/(total+2)}

    def decide(self, state, goal, *, correction_of=None, min_support=3, threshold=0.7):
        """Commit a one-step forecast before the caller supplies the outcome."""
        if type(min_support) is not int or min_support < 1 or not 0 <= threshold <= 1:
            raise ValueError("Invalid evidence requirements")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            exclude = None
            if correction_of is not None:
                row = self.db.execute("""
                    SELECT action FROM decision WHERE id=? AND state=? AND goal=?
                    AND actual<>prediction
                """, (correction_of, state, goal)).fetchone()
                if not row:
                    raise ValueError("Expected a failed decision for this state and goal")
                if self.db.execute("SELECT 1 FROM decision WHERE correction_of=?",
                                   (correction_of,)).fetchone():
                    raise ValueError("Correction already recorded")
                exclude = row[0]
            status, path = self.plan(state, goal, evidence=(min_support, threshold),
                                     excluded_first=exclude)
            if status != "found":
                return {"status": "need evidence" if status == "no known path" else status}
            if not path:
                return {"status": "goal reached"}
            action, prediction = path[0]
            stats = self.assess(state, action, prediction)
            decision = self.db.execute("""
                INSERT INTO decision(state,goal,action,prediction,probability,support,correction_of)
                VALUES(?,?,?,?,?,?,?)
            """, (state, goal, action, prediction, stats["probability"],
                  stats["support"], correction_of)).lastrowid
            return dict(stats, status="proposed", id=decision, action=action,
                        prediction=prediction, path=path)

    def resolve(self, decision, actual, source):
        """Commit observation and forecast outcome together, exactly once per ID."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("""
                SELECT state,action,prediction,actual,source FROM decision WHERE id=?
            """, (decision,)).fetchone()
            if row is None:
                raise ValueError("Unknown decision")
            state, action, prediction, previous, origin = row
            if previous is not None:
                if (actual, source) != (previous, origin):
                    raise ValueError("Conflicting observation")
                return actual == prediction
            if not isinstance(actual, str) or not actual.strip():
                raise ValueError("Supply an observed outcome")
            event = self._record_transition(state, action, actual, prediction, source)
            self.db.execute("""
                UPDATE decision SET actual=?,source=?,resolved=CURRENT_TIMESTAMP WHERE id=?
            """, (actual, source, decision))
        self.working.append(event)
        return actual == prediction

    def report(self, state, goal):
        cursor = self.db.execute("""
            SELECT action,prediction,count(*) AS resolved,
                   sum(actual<>prediction) AS mistakes,
                   avg(probability) AS mean_forecast,avg(actual=prediction) AS accuracy,
                   avg((probability-(actual=prediction))*
                       (probability-(actual=prediction))) AS brier,
                   count(correction_of) AS corrections,
                   sum(correction_of IS NOT NULL AND actual=prediction) AS corrected_steps
            FROM decision WHERE state=? AND goal=? AND actual IS NOT NULL
            GROUP BY action,prediction ORDER BY mistakes DESC,action,prediction
        """, (state, goal))
        keys = [field[0] for field in cursor.description]
        return [dict(zip(keys, row)) for row in cursor]
