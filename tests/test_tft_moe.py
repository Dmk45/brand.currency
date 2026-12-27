import unittest

import torch

from brand_currency_data.models import TFTModel


class TestTFTModel(unittest.TestCase):
    def _run(self, **kwargs):
        torch.manual_seed(0)
        model = TFTModel(n_past_vars=5, n_future_vars=2, n_quantiles=3, d_model=16, n_heads=4, **kwargs)
        past = torch.randn(4, 30, 5)
        future = torch.randn(4, 7, 2)
        out = model(past, future, timeframe_ids=torch.randint(0, kwargs.get("n_horizons", 3), (4,)) if kwargs.get("use_moe") else None)
        self.assertEqual(out.shape, (4, 7, 3))
        loss = out.mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        return model, out

    def test_plain_tft(self):
        self._run(use_moe=False)

    def test_moe_tft_learned_routing(self):
        self._run(use_moe=True, routing="learned", n_horizons=3, moe_threshold=0.5)

    def test_moe_tft_magnitude_routing(self):
        self._run(use_moe=True, routing="magnitude", n_horizons=3, moe_threshold=0.5)

    def test_no_future_covariates(self):
        torch.manual_seed(0)
        model = TFTModel(n_past_vars=5, n_quantiles=3, d_model=16, n_heads=4, use_moe=False)
        out = model(torch.randn(2, 20, 5), n_future_steps=5)
        self.assertEqual(out.shape, (2, 5, 3))


if __name__ == "__main__":
    unittest.main()
