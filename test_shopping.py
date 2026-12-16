import pytest
from shopping import (
    load_data, str_to_float, str_to_int, month_to_number,
    visitor_type, weekend, revenue, train_model, evaluate
    )
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

def test_load_data(tmp_path):
    HEADER = (
    "Administrative,Administrative_Duration,Informational,Informational_Duration,"
    "ProductRelated,ProductRelated_Duration,BounceRates,ExitRates,PageValues,"
    "SpecialDay,Month,OperatingSystems,Browser,Region,TrafficType,VisitorType,"
    "Weekend,Revenue\n"
)
    csv_file = tmp_path / "shopping.csv"
    csv_file.write_text(
        HEADER
        + "0,0,0,0,1,0,0.2,0.2,0,0,Feb,1,1,1,1,Returning_Visitor,FALSE,FALSE\n"
        + "3,45.5,1,10.25,20,300.75,0.01,0.05,12.5,0.4,June,2,3,4,5,New_Visitor,TRUE,TRUE\n"
    )
    evidence, labels = load_data(str(csv_file))

    assert evidence == [
        [0, 0.0, 0, 0.0, 1, 0.0, 0.2, 0.2, 0.0, 0.0, 1, 1, 1, 1, 1, 1, 0],
        [3, 45.5, 1, 10.25, 20, 300.75, 0.01, 0.05, 12.5, 0.4, 5, 2, 3, 4, 5, 0, 1],
    ]
    assert labels == [0, 1]
    assert all(len(row) == 17 for row in evidence)  # Revenue is not in evidence
    assert isinstance(evidence[1][0], int)          # Administrative
    assert isinstance(evidence[1][1], float)        # Administrative_Duration


    def test_str_to_float():
        row = {"a": "1.5", "b": "2", "c": "untouched"}
        str_to_float(row, "a", "b")
        assert row == {"a": 1.5, "b": 2.0, "c": "untouched"}
        assert isinstance(row["b"], float)


    def test_str_to_int():
        row = {"a": "7", "b": "0", "c": "untouched"}
        str_to_int(row, "a", "b")
        assert row == {"a": 7, "b": 0, "c": "untouched"}
        assert isinstance(row["a"], int)


    @pytest.mark.parametrize("name, number", [
        ("Feb", 1), ("Mar", 2), ("May", 4), ("June", 5), ("Jul", 6),
        ("Aug", 7), ("Sep", 8), ("Oct", 9), ("Nov", 10), ("Dec", 11),
    ])
    def test_month_to_number(name, number):
        row = {"Month": name}
        month_to_number(row)
        assert row["Month"] == number


    @pytest.mark.parametrize("text, expected", [
        ("Returning_Visitor", 1), ("New_Visitor", 0), ("Other", 0),
    ])
    def test_visitor_type(text, expected):
        row = {"VisitorType": text}
        visitor_type(row)
        assert row["VisitorType"] == expected


    @pytest.mark.parametrize("text, expected", [("TRUE", 1), ("FALSE", 0)])
    def test_weekend(text, expected):
        row = {"Weekend": text}
        weekend(row)
        assert row["Weekend"] == expected


    @pytest.mark.parametrize("text, expected", [("TRUE", 1), ("FALSE", 0)])
    def test_revenue(text, expected):
        row = {"Revenue": text}
        revenue(row)
        assert row["Revenue"] == expected

def test_train_model():
    evidence = [[0], [1], [10]]
    labels = [0, 1, 0]
    model = train_model(evidence, labels)

    assert isinstance(model, KNeighborsClassifier)
    assert model.n_neighbors == 1
    # k=1 follows the single nearest point (label 1); k=3 would vote 0.
    assert list(model.predict([[0.9]])) == [1]
    assert list(model.predict([[9]])) == [0]

@pytest.mark.parametrize("labels, predictions, expected", [
    ([0, 0, 1, 1, 1], [0, 1, 1, 0, 1], (2 / 3, 1 / 2)),  # mixed
    ([0, 0, 1, 1], [0, 0, 1, 1], (1.0, 1.0)),            # all correct
    ([0, 0, 1, 1], [1, 1, 0, 0], (0.0, 0.0)),            # all wrong
    ([0, 0, 1, 1], [1, 1, 1, 1], (1.0, 0.0)),            # always predicts 1
    ([0, 1, 1, 1], [1, 0, 0, 0], (0.0, 0.0)),            # always predicts the opposite
    ([0, 0, 1, 1, 1], np.array([0, 1, 1, 0, 1]), (2 / 3, 1 / 2)),  # array, as in main()
    ])
def test_evaluate(labels, predictions, expected):
    sensitivity, specificity = evaluate(labels, predictions)
    assert sensitivity == pytest.approx(expected[0])
    assert specificity == pytest.approx(expected[1])
    assert isinstance(sensitivity, float)
    assert isinstance(specificity, float)

