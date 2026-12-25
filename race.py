import time


class TagState:
    __slots__ = ("tag_id", "side", "laps", "last_cross", "finished",
                 "position", "finish_total", "center", "lost_frames")

    def __init__(self, tag_id):
        self.tag_id = tag_id
        self.side = None
        self.laps = []
        self.last_cross = None
        self.finished = False
        self.position = None
        self.finish_total = None
        self.center = None
        self.lost_frames = 0


class RaceCore:

    def __init__(self, line_orient='h', laps_total=3, hyst=20, min_lap=0.5):
        self.line_orient = line_orient
        self.laps_total = laps_total
        self.hyst = hyst
        self.min_lap = min_lap
        self.reset()

    def reset(self):
        self.tags = {}
        self.running = False
        self.race_start = None
        self.finish_counter = 0
        self.countdown_end = None

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def _coord(self, cx, cy):
        return cx if self.line_orient == 'v' else cy

    def update(self, detections, frame_shape, now, frame=None, photo_cb=None):
        H, W = frame_shape[:2]
        line = W // 2 if self.line_orient == 'v' else H // 2

        seen = set()
        for d in detections:
            tid = int(d['id'])
            seen.add(tid)
            cx, cy = d['center']
            st = self.tags.get(tid)
            if st is None:
                st = TagState(tid)
                self.tags[tid] = st
            st.center = (cx, cy)
            st.lost_frames = 0

            c = self._coord(cx, cy)
            side = 0
            if c < line - self.hyst:
                side = -1
            elif c > line + self.hyst:
                side = 1

            if st.side is None:
                if side != 0:
                    st.side = side
            elif side != 0 and side != st.side:
                # --- ПЕРЕСЕЧЕНИЕ ЛИНИИ ---
                if self.running and not st.finished:
                    if self.race_start is None:
                        self.race_start = now
                    ok = (st.last_cross is None) or (now - st.last_cross >= self.min_lap)
                    if ok:
                        lap_time = now - (st.last_cross if st.last_cross else self.race_start)
                        photo = photo_cb(tid, len(st.laps) + 1, frame) if photo_cb else None
                        st.laps.append((now, lap_time, photo))
                        st.last_cross = now
                        if len(st.laps) >= self.laps_total:
                            st.finished = True
                            self.finish_counter += 1
                            st.position = self.finish_counter
                            st.finish_total = now - self.race_start
                st.side = side

        for tid, st in self.tags.items():
            if tid not in seen:
                st.lost_frames += 1
                if st.lost_frames > 30:
                    st.side = None
                    st.lost_frames = 0

    def stats(self):
        out = []
        for st in self.tags.values():
            laps = [{"t": round(lt, 3), "ts": round(ts, 3), "photo": ph}
                    for ts, lt, ph in st.laps]
            best = min((lt for _, lt, _ in st.laps), default=None)
            avg = (sum(lt for _, lt, _ in st.laps) / len(st.laps)) if st.laps else None
            out.append({
                "id": st.tag_id,
                "laps": laps,
                "lap_count": len(st.laps),
                "best_lap": round(best, 3) if best is not None else None,
                "avg_lap": round(avg, 3) if avg is not None else None,
                "finished": st.finished,
                "position": st.position,
                "total": round(st.finish_total, 3) if st.finish_total is not None else None,
                "center": st.center,
            })
        out.sort(key=lambda r: (r["position"] is None, r["position"] or 0,
                                -r["lap_count"], r["id"]))
        return {
            "running": self.running,
            "race_start": self.race_start,
            "laps_total": self.laps_total,
            "line_orient": self.line_orient,
            "countdown_end": self.countdown_end,
            "tags": out,
        }
