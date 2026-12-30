from cuts import *


def refit(tag, extra, keys, method="highs-ipm"):
    B, L, a, c, s = load(tag, extra)
    Hs = [evaluate(a[j], c[j], b) for j, b in keys]
    seq = (fit(B, L, H, "highs-ipm") for H in Hs)
    for (j, b), h, (w, dt) in zip(keys, Hs, seq):
        print(tag, extra, j, b, h @ w, round(dt, 2), flush=True)
        np.savez_compressed(root / f"{tag}-refit{extra}-{j}-{b}.npz", w=w, dt=dt)


if __name__ == "__main__":
    for tag in sys.argv[1]:
        keys = [(1, 4), (0, 8), (0, 2), (2, 4), (3, 4), (0, 6)]
        refit(tag, int(sys.argv[2]), keys, sys.argv[3])
