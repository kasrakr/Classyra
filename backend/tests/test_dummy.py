import pytest
from .test_training import finish, request, split, start, texts, value


@pytest.mark.parametrize("strategy", ["prior", "stratified"])
def test_dummy_baseline_scores_like_guessing(client, strategy):
    dataset = texts(client)
    made = split(client, dataset, strategy="random")
    run = finish(client, start(client, request(dataset, made, "dummy", params={"strategy": strategy})))
    assert run["state"] == "succeeded"
    assert value(run["metrics"]["val"], "f1_micro") < 0.9
