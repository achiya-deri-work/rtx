"""SM120 fixed-scale K512 schedules. Compile only complete, legal pipelines."""

from dataclasses import astuple, dataclass, replace
from random import Random

PREFIX = "pipe1_"


@dataclass(frozen=True)
class Pipeline:
    # Prep and GEMM must agree on the launch dependency and operand layouts.
    pack: str = "joint"
    warps: int = 8
    pdl: int = 1
    engine: str = "coop"
    m: int = 128
    n: int = 128
    k: int = 128
    stages: int = 4
    store_m: int = 64
    store_n: int = 64
    slots: int = 2
    stripe: int = 1
    prefetch: int = 1
    unroll: int = 0

    @property
    def key(self):
        return PREFIX + "_".join(map(str, astuple(self)))

    @classmethod
    def parse(cls, key):
        if not isinstance(key, str) or not key.startswith(PREFIX):
            raise ValueError("Invalid pipeline key")
        try:
            pack, warps, pdl, engine, *sizes = key[len(PREFIX) :].split("_")
            result = cls(pack, int(warps), int(pdl), engine, *map(int, sizes))
            if result.key == key:
                return result
        except (TypeError, ValueError):
            pass
        raise ValueError("Invalid pipeline encoding")

    @property
    def resident(self):
        return self.engine in ("async", "parallel")

    @property
    def overlay(self):
        return self.resident and self.store_m * self.store_n * self.slots > 8192

    @property
    def smem(self):
        # Each 128-row scale panel is full size even for 64-row data tiles.
        ring = self.stages * self.k * ((self.m + self.n) // 2 + 16)
        return ring + (
            0 if self.overlay else 2 * self.store_m * self.store_n * self.slots
        )

    def legal(self, rows, width, sms):
        if min(rows, width, sms) < 1 or rows % 128 or width % 128:
            return False
        if self.engine == "warp":
            # Both packers cover 9216 jobs and feed 128 independent output CTAs.
            return (
                (rows, width) == (4096, 512)
                and sms >= 128
                and self in (WARP_OUT, FRONT_PACK)
            )
        if self.pack not in ("joint", "split", "x", "w", "both") or self.warps not in (
            2,
            4,
            8,
            16,
        ):
            return False
        if (
            self.pdl not in (0, 1)
            or self.prefetch not in (0, 1)
            or self.unroll not in (0, 1, 2, 3)
        ):
            return False
        if self.engine not in ("coop", "ping", "async", "parallel", "vector"):
            return False
        if (self.m, self.n) not in ((128, 128), (64, 128), (64, 64)):
            return False
        if self.k not in (128, 256) or self.stages not in range(2, 512 // self.k + 1):
            return False
        if self.stripe not in (1, 2) or width % (128 * self.stripe):
            return False
        if self.m == 64 and (
            self.engine != "ping" or self.k != 128 or self.stripe != 1
        ):
            return False
        if self.engine != "ping" and rows * width > sms * 128 * 128:
            return False
        if self.engine == "vector":
            # No output ring. Pack W in the lane order required by direct stores.
            if (
                self.k != 128
                or self.store_m != 64
                or self.store_n not in (2, 4, 8, 16)
                or self.slots != 0
            ):
                return False
        elif self.engine == "ping":
            if (
                self.slots not in (2, 4)
                or self.store_m != 64
                or self.store_n not in (32, 64)
            ):
                return False
        elif (
            self.slots not in (1, 2, 4)
            or self.store_m not in (64, 128)
            or self.store_n not in (64, 128)
        ):
            return False
        if self.store_m * self.store_n * self.slots > 16384 or self.smem > 96 * 1024:
            return False
        if self.resident and (self.stages != 4 or self.prefetch != 1 or self.unroll):
            return False
        if self.pack in ("x", "w", "both") and self.engine != "async":
            return False
        if self.pack == "both" and (self.pdl or self.warps != 8):
            return False
        return self.k == 128 or self.unroll in (0, 1)

    def gemm(self):
        # Joint and split pack launches produce identical MMA operands.
        if self.engine == "warp":
            return WARP_OUT if self == FRONT_PACK else self
        return replace(
            self, warps=8, pack="joint" if self.pack == "split" else self.pack
        )


# Eight private 32x64 BF16 panels. Each warp stores a 16x16 subtile
# per exchange. Retain the measured combination as one portfolio entry.
WARP_OUT = Pipeline(
    engine="warp",
    warps=12,
    stages=2,
    store_m=32,
    store_n=64,
    slots=8,
    stripe=2,
    unroll=3,
)
FRONT_PACK = replace(WARP_OUT, pack="front", warps=4)


def portfolio(rows, width, sms):
    """Incumbents first, then diverse bundles before nearby refinements."""
    base = Pipeline()
    ping = replace(base, engine="ping")
    cp = replace(base, engine="async")
    # Both 5090s independently chose two stages, producer and consumer
    # unrolled, with different stripe widths in the first 64-trial sweep.
    fast = replace(base, stages=2, unroll=3)
    seeds = [
        replace(fast, stripe=2),
        fast,
        WARP_OUT,
        FRONT_PACK,
        replace(fast, engine="vector", store_n=4, slots=0),
        base,
        replace(base, stages=3, unroll=3, warps=4),
        replace(base, prefetch=0, unroll=1, stripe=2),
        replace(cp, engine="parallel", store_m=128),
        replace(cp, store_n=128),
        replace(base, pack="split", warps=4),
        replace(ping, k=256, stripe=2, stages=2),
        replace(ping, m=64, stages=3, store_n=32, slots=4),
        replace(base, warps=16, pdl=0, stages=2),
        replace(cp, pack="x"),
        replace(cp, pack="w"),
        replace(cp, pack="both", pdl=0),
        replace(ping, m=64, n=64, stages=2),
        replace(ping, slots=4, store_n=32),
        replace(base, k=256, stages=2),
        replace(base, stages=3, store_m=128, store_n=128, slots=1),
    ]
    seen = set()

    def emit(p):
        if p not in seen and p.legal(rows, width, sms):
            seen.add(p)
            yield p

    for p in seeds:
        yield from emit(p)
    # Sample joint schedules without enumerating the Cartesian product.
    # Stable prefixes let refine=True extend the previous budget in place.
    rng = Random(711)
    layouts = [
        ("coop", 128, 128),
        ("ping", 128, 128),
        ("ping", 64, 128),
        ("ping", 64, 64),
        ("parallel", 128, 128),
        ("async", 128, 128),
    ]
    for _ in range(256):
        rng.shuffle(layouts)
        for engine, m, n in layouts:
            p = Pipeline(engine=engine, m=m, n=n)
            if engine != "ping" and rows * width > sms * 16384:
                continue
            k = rng.choice((128, 128, 256)) if m == 128 and not p.resident else 128
            stores = (
                ((64, 32, 4), (64, 64, 2), (64, 32, 2))
                if engine == "ping"
                else (
                    (64, 64, 2),
                    (128, 64, 1),
                    (64, 128, 1),
                    (64, 64, 1),
                    (128, 128, 1),
                    (64, 128, 2),
                )
            )
            a, b, c = rng.choice(stores)
            yield from emit(
                replace(
                    p,
                    k=k,
                    stages=4 if p.resident else rng.randint(2, 512 // k),
                    store_m=a,
                    store_n=b,
                    slots=c,
                    stripe=1 if m == 64 or width % 256 else rng.choice((1, 2)),
                    unroll=0 if p.resident else rng.randrange(512 // k),
                    prefetch=1 if p.resident else rng.randrange(2),
                    warps=rng.choice((2, 4, 8, 16)),
                    pdl=rng.choice((0, 1, 1, 1)),
                    pack=rng.choice(("joint", "joint", "joint", "split")),
                )
            )
