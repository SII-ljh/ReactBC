import torch, glob

ckpts = sorted(glob.glob("checkpoint/RPSB-FT-Schedule/leftnet-ts_guess_NEBCI-xtb-ema-caeea8271326/sb-epoch=*.ckpt"))
for p in ckpts:
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    nan_count = sum(1 for v in state.values() if torch.isnan(v).any())
    epoch = p.split("epoch=")[1].split("-")[0]
    status = "<-- CORRUPTED" if nan_count > 0 else "OK"
    print(f"epoch {epoch:>3s}: {nan_count}/{len(state)} params with NaN {status}")
