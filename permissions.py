
# Only these roles are recognized by the application.

VALID_ROLES = {
    "intern",
    "employee",
    "engineer",
    "finance_manager",
    "hr_manager",
    "legal_counsel",
    "executive",
}


def validate_role(user_role: str) -> bool:
    return (
        isinstance(user_role, str)
        and user_role in VALID_ROLES
    )
