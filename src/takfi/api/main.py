"""HTTP API for the customer and operator views.

    uv run uvicorn takfi.api.main:app --port 8000        # then http://localhost:8000/docs

Every number comes from takfi.api.service (model, Monte Carlo through the allowance engine,
frozen test evaluation). `at` = an ISO time inside the customer's 3rd cycle; default = demo clock.
"""
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from takfi.api.service import SAFETY, Store
from takfi.generator.config import ROOT

STORE: Store | None = None


def _warm(store: Store, n: int) -> None:
    """Precompute the slow Monte Carlo answers for the highest-risk customers at the demo clock."""
    for c in store.customers(None, n):
        try:
            store.forecast(c["customer_id"])
            store.recommendations(c["customer_id"])
        except Exception:  # warm-up only: a failure here must not stop the server
            pass


@asynccontextmanager
async def lifespan(_: FastAPI):
    global STORE
    STORE = Store(os.environ.get("TAKFI_RUN", "n10000"))
    threading.Thread(target=_warm, args=(STORE, int(os.environ.get("TAKFI_WARM", "40"))), daemon=True).start()
    yield


app = FastAPI(title="تكفي؟ | Will It Last? API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Elapsed-ms"] = f"{(time.perf_counter() - t0) * 1000:.0f}"
    return resp


def _s() -> Store:
    if STORE is None:
        raise HTTPException(503, "loading")
    return STORE


def _call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except KeyError as e:
        raise HTTPException(404, f"unknown: {e}") from e


@app.get("/health")
def health():
    s = _s()
    return {"ok": True, "run": s.name, "customers": len(s.ids), "demo_clock": s.clock.isoformat(), "model": s.version}


@app.get("/customers")
def customers(at: str | None = None, limit: int = Query(50, le=2000), min_risk: float = 0.0):
    return _s().customers(at, limit, min_risk)


@app.get("/customers/{cid}/status")
def status(cid: str, at: str | None = None):
    return _call(_s().status, cid, at)


@app.get("/customers/{cid}/history")
def history(cid: str, at: str | None = None):
    return _call(_s().history, cid, at)


@app.get("/customers/{cid}/forecast")
def forecast(cid: str, at: str | None = None):
    return _call(_s().forecast, cid, at)


@app.get("/customers/{cid}/explain")
def explain(cid: str, at: str | None = None):
    return _call(_s().explain, cid, at)


@app.get("/customers/{cid}/recommendations")
def recommendations(cid: str, at: str | None = None, safety: float = Query(SAFETY, ge=0.5, le=0.95)):
    return _call(_s().recommendations, cid, at, safety)


@app.get("/customers/{cid}/whatif")
def whatif(cid: str, at: str | None = None, addons: str = "", reduce: float = Query(0.0, ge=0, le=0.9),
           increase: float = Query(0.0, ge=0, le=4.0)):
    ids = tuple(a for a in addons.split(",") if a)
    return _call(_s().whatif, cid, at, ids, reduce, increase)


@app.get("/customers/{cid}/dna")
def dna(cid: str, at: str | None = None):
    return _call(_s().dna, cid, at)


@app.get("/customers/{cid}/plans")
def plans(cid: str, at: str | None = None):
    return _call(_s().plans, cid, at)


@app.get("/customers/{cid}/risk-timeline")
def risk_timeline(cid: str):
    return _call(_s().risk_timeline, cid)


@app.get("/alert-presets")
def alert_presets():
    return _s().alert_presets()


@app.get("/customers/{cid}/addons")
def addons(cid: str):
    s = _s()
    if cid not in s.plan:
        raise HTTPException(404, cid)
    cat = s.cats[s.operator[cid]]
    return [{"id": a.addon_id, "name": a.name, "general_gb": a.general_gb, "social_gb": a.social_gb,
             "validity_days": a.validity_days, "price_sar": a.price_halala / 100}
            for a in sorted(cat.addons.values(), key=lambda a: a.price_halala)]


@app.get("/operator/overview")
def overview(at: str | None = None):
    return _s().overview(at)


@app.get("/operator/risk-list")
def risk_list(at: str | None = None, limit: int = Query(30, le=500)):
    return _s().customers(at, limit, 0.0)


@app.get("/operator/performance")
def performance():
    return _s().performance()


@app.get("/business/impact")
def impact(scenario: str = "medium"):
    from takfi.business.impact import compute
    return _call(compute, scenario)


# ------------------------------------------------------------------ postpaid (مفوتر), built on the same store
POST = None


def _p():
    global POST
    if POST is None:
        from takfi.postpaid.service import PostpaidStore
        POST = PostpaidStore(_s())
    return POST


@app.get("/postpaid/customers")
def postpaid_customers():
    return _p().customers()


@app.get("/postpaid/customers/{cid}")
def postpaid_customer(cid: str):
    return _call(_p().customer, cid)


@app.get("/postpaid/operator")
def postpaid_operator():
    return _p().operator()


WEB = ROOT / "web_static"
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(WEB / "index.html")
