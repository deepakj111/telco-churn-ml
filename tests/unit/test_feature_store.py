import pandas as pd
import pytest

from src.features.feature_store import (
    AVG_CHARGE_PER_SERVICE,
    CHARGE_TO_TENURE_RATIO,
    CHARGES_GAP,
    ENGINEERED_FEATURES,
    HAS_PROTECTION_BUNDLE,
    IS_AUTO_PAY,
    M2M_AND_FIBER,
    SERVICE_ADOPTION_COUNT,
    TENURE_GROUP,
    TENURE_GROUP_ORDER,
    engineer_features,
    get_binary_features,
    get_categorical_features,
    get_engineered_feature_names,
    get_feature_names,
    get_numerical_features,
)


@pytest.fixture
def base_row() -> dict:
    return {
        "gender": "Male",
        "SeniorCitizen": "0",
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 844.20,
    }


@pytest.fixture
def base_df(base_row) -> pd.DataFrame:
    return pd.DataFrame([base_row])


@pytest.fixture
def multi_row_df(base_row) -> pd.DataFrame:
    senior_auto_pay = {
        **base_row,
        "SeniorCitizen": "1",
        "TechSupport": "Yes",
        "OnlineSecurity": "Yes",
        "PaymentMethod": "Bank transfer (automatic)",
        "InternetService": "DSL",
        "Contract": "Two year",
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "TotalCharges": 0.0,
    }
    return pd.DataFrame([base_row, senior_auto_pay])


class TestEngineerFeaturesShape:
    def test_row_count_unchanged(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert len(result) == len(multi_row_df)

    def test_adds_exact_engineered_columns(self, base_df):
        result = engineer_features(base_df)
        new_cols = [c for c in result.columns if c not in base_df.columns]
        assert len(new_cols) == len(ENGINEERED_FEATURES) == 8

    def test_all_engineered_feature_names_present(self, base_df):
        result = engineer_features(base_df)
        for feat in ENGINEERED_FEATURES:
            assert feat in result.columns

    def test_does_not_mutate_input(self, base_df):
        original_cols = list(base_df.columns)
        engineer_features(base_df)
        assert list(base_df.columns) == original_cols

    def test_missing_required_column_raises_key_error(self, base_df):
        broken = base_df.drop(columns=["tenure"])
        with pytest.raises(KeyError):
            engineer_features(broken)


class TestEngineeredFeatureLogic:
    def test_tenure_group_valid_bins(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[TENURE_GROUP].iloc[0] == "7-12m"
        assert result[TENURE_GROUP].iloc[1] == "0-6m"
        assert set(result[TENURE_GROUP]).issubset(set(TENURE_GROUP_ORDER))

    def test_service_adoption_count(self, base_df):
        # PhoneService(1) + InternetService(1) + OnlineBackup(1) = 3
        result = engineer_features(base_df)
        assert result[SERVICE_ADOPTION_COUNT].iloc[0] == 3

    def test_has_protection_bundle(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[HAS_PROTECTION_BUNDLE].iloc[0] == 0
        assert result[HAS_PROTECTION_BUNDLE].iloc[1] == 1

    def test_charge_to_tenure_ratio_no_zero_div(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[CHARGE_TO_TENURE_RATIO].iloc[0] == pytest.approx(70.35 / 13)
        assert result[CHARGE_TO_TENURE_RATIO].iloc[1] == pytest.approx(70.35 / 1)

    def test_avg_charge_per_service(self, base_df):
        result = engineer_features(base_df)
        assert result[AVG_CHARGE_PER_SERVICE].iloc[0] == pytest.approx(70.35 / 4)

    def test_charges_gap(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[CHARGES_GAP].iloc[0] == pytest.approx(844.20 - 70.35 * 12)
        assert result[CHARGES_GAP].iloc[1] == pytest.approx(0.0)

    def test_is_auto_pay(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[IS_AUTO_PAY].iloc[0] == 0
        assert result[IS_AUTO_PAY].iloc[1] == 1

    def test_m2m_and_fiber(self, multi_row_df):
        result = engineer_features(multi_row_df)
        assert result[M2M_AND_FIBER].iloc[0] == 1
        assert result[M2M_AND_FIBER].iloc[1] == 0


class TestFeatureRouting:
    def test_routing_lists_disjoint_and_complete(self):
        cat = set(get_categorical_features())
        num = set(get_numerical_features())
        binary = set(get_binary_features())
        assert not (cat & num)
        assert not (cat & binary)
        assert not (num & binary)
        assert len(get_feature_names()) == len(cat) + len(num) + len(binary)

    def test_get_engineered_feature_names_returns_8(self):
        assert len(get_engineered_feature_names()) == 8
