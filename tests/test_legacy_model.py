from dataclasses import asdict
import json

from pde_control.records import file_hash


def test_historical_v_aff0_dev_checkpoint_is_loaded_through_public_api(tmp_path):
    import torch
    from pde_control.e10.models import load_model
    from pde_control.e3.l3.models import build_model
    from pde_control.models import Scale

    scale = Scale(u=1.2, a=2.0, delta=0.3)
    identity = torch.eye(64, dtype=torch.float64)
    k_hat = [[0.0] * 64 for _ in range(3)]
    k_hat[0][0] = 0.5
    deviation = {"k_hat": k_hat, "residual_rms_component": 2.0}
    model = build_model(identity, scale, structure="V-aff0-dev", init_seed=927, deviation=deviation)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.B_dev[0, 2] = 2.0
        model.B0[0, 2] = 4.0
    checkpoint = tmp_path / "model.pt"
    torch.save({
        "status": "complete",
        "config": {"architecture": "V-aff0-dev", "width": 128, "seed": 927},
        "scale": asdict(scale),
        "deviation": deviation,
        "weights": model.state_dict(),
    }, checkpoint)
    (tmp_path / "training.json").write_text(json.dumps({
        "status": "complete", "pilot": False, "model_sha256": file_hash(checkpoint),
    }))
    restored = load_model(checkpoint, actions=3)
    assert restored.training is False
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    q = torch.zeros(2, 64, dtype=torch.float64)
    q[:, 0] = torch.tensor([4.0, -2.0], dtype=torch.float64)
    a = torch.zeros(2, 3, dtype=torch.float64)
    a[:, 0] = torch.tensor([3.0, 5.0], dtype=torch.float64)
    expected = q.clone()
    expected[:, 2] = 0.3 * (a[:, 0] + 0.5 * q[:, 0])
    with torch.no_grad():
        torch.testing.assert_close(restored(q, a), expected, atol=1e-15, rtol=0)
