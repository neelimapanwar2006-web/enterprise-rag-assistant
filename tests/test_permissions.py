
from permissions import validate_role


def test_valid_employee_role():
    assert validate_role("employee") is True


def test_valid_finance_manager_role():
    assert validate_role("finance_manager") is True


def test_valid_legal_counsel_role():
    assert validate_role("legal_counsel") is True


def test_invalid_guest_role():
    assert validate_role("guest") is False


def test_invalid_empty_role():
    assert validate_role("") is False


def test_invalid_none_role():
    assert validate_role(None) is False
