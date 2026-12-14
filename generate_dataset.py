
from pathlib import Path

DATA_DIR = Path("data")

DOCUMENTS = [
    # HR: 8 documents
    ("hr", "hr_leave_policy", "Leave Policy",
     "Employees receive 18 days of paid annual leave and 10 days of sick leave per calendar year. Leave requests must be submitted through the HR portal. Managers approve requests based on team availability.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_travel_policy", "Travel and Expense Policy",
     "Employees travelling for business can claim up to $75 per day for meals. Hotel expenses require manager approval. Receipts must be submitted within 10 business days after travel.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_remote_work", "Remote Work Policy",
     "Employees may work remotely up to three days per week with manager approval. Employees must remain available during core working hours from 10 AM to 4 PM.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_onboarding", "Employee Onboarding Guide",
     "New employees must complete identity verification, tax documentation and security training during their first five working days. HR coordinates onboarding.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_performance", "Performance Review Policy",
     "Employee performance reviews take place twice each year. Managers evaluate objectives, collaboration, quality of work and professional development.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_holidays", "Holiday Calendar",
     "The company observes New Year's Day, Independence Day, Christmas Day and designated regional holidays. HR publishes the annual holiday calendar.",
     ["employee", "hr_manager", "executive"], "internal"),

    ("hr", "hr_recruitment", "Recruitment Process",
     "Recruitment includes application screening, technical or functional interviews and a final hiring decision. HR maintains candidate records.",
     ["hr_manager", "executive"], "confidential"),

    ("hr", "hr_compensation", "Compensation Planning",
     "Compensation reviews consider performance, role responsibilities, market benchmarks and approved department budgets. Individual salary information is confidential.",
     ["hr_manager", "executive"], "restricted"),

    # Finance: 8 documents
    ("finance", "fin_q3_revenue", "Q3 Revenue Report",
     "The company's Q3 revenue was $12.4 million, representing 8 percent growth compared with Q2. Enterprise subscriptions contributed $7.2 million.",
     ["finance_manager", "executive"], "restricted"),

    ("finance", "fin_q2_revenue", "Q2 Revenue Report",
     "The company's Q2 revenue was $11.48 million. Enterprise subscriptions contributed $6.8 million, while small business subscriptions contributed $4.68 million.",
     ["finance_manager", "executive"], "restricted"),

    ("finance", "fin_annual_budget", "Annual Budget",
     "The approved annual operating budget is $24 million. Engineering receives $8 million, Sales receives $6 million and HR receives $2 million.",
     ["finance_manager", "executive"], "restricted"),

    ("finance", "fin_expenses", "Expense Reimbursement Rules",
     "Employees must submit expense claims with supporting receipts. Claims above $500 require department head approval. Finance processes approved claims within 15 business days.",
     ["finance_manager", "executive"], "confidential"),

    ("finance", "fin_forecast", "Financial Forecast",
     "The finance team forecasts annual revenue growth of 12 percent. Forecasts are reviewed monthly and updated based on actual sales performance.",
     ["finance_manager", "executive"], "restricted"),

    ("finance", "fin_payroll", "Payroll Summary",
     "Payroll is processed on the last working day of each month. Payroll records include employee compensation, deductions and applicable taxes.",
     ["finance_manager", "executive"], "restricted"),

    ("finance", "fin_vendor_payments", "Vendor Payment Policy",
     "Vendor invoices must include a valid purchase order and tax information. Standard payment terms are 30 days after invoice approval.",
     ["finance_manager", "executive"], "confidential"),

    ("finance", "fin_audit", "Internal Audit Report",
     "The internal audit identified opportunities to improve invoice reconciliation and expense documentation. Finance owns the remediation plan.",
     ["finance_manager", "executive"], "restricted"),

    # Engineering: 7 documents
    ("engineering", "eng_architecture", "System Architecture",
     "The application uses a modular architecture with an API layer, business logic services and a PostgreSQL database. Services communicate through REST APIs.",
     ["employee", "engineer", "executive"], "internal"),

    ("engineering", "eng_deployment", "Deployment Guide",
     "Applications are deployed through the CI/CD pipeline. Automated tests must pass before production deployment. Production releases require approval.",
     ["employee", "engineer", "executive"], "internal"),

    ("engineering", "eng_api", "API Development Standards",
     "REST APIs must use consistent resource naming, appropriate HTTP status codes and documented request and response schemas.",
     ["employee", "engineer", "executive"], "internal"),

    ("engineering", "eng_security", "Engineering Security Standards",
     "Secrets must be stored in approved secret managers. Passwords must never be committed to source control. All external inputs require validation.",
     ["engineer", "executive"], "confidential"),

    ("engineering", "eng_database", "Database Standards",
     "Database changes must be version controlled through migrations. Queries should use parameterized statements and appropriate indexes.",
     ["employee", "engineer", "executive"], "internal"),

    ("engineering", "eng_incident", "Incident Response Procedure",
     "Engineering incidents must be logged, classified by severity and assigned an owner. Critical incidents require immediate escalation.",
     ["engineer", "executive"], "confidential"),

    ("engineering", "eng_testing", "Software Testing Guidelines",
     "All critical business logic must have automated tests. Pull requests require code review and successful test execution before merging.",
     ["employee", "engineer", "executive"], "internal"),

    # Legal: 7 documents
    ("legal", "legal_contracts", "Contract Management Policy",
     "All customer and vendor contracts must be reviewed by the legal team before signature. Executed contracts must be stored in the approved repository.",
     ["legal_counsel", "executive"], "confidential"),

    ("legal", "legal_privacy", "Data Privacy Policy",
     "Personal data must be collected only for legitimate business purposes. Access must be limited to authorized personnel and retention rules must be followed.",
     ["employee", "legal_counsel", "executive"], "internal"),

    ("legal", "legal_compliance", "Regulatory Compliance Guide",
     "Departments must follow applicable regulatory requirements. Compliance concerns must be reported to the legal and compliance teams.",
     ["employee", "legal_counsel", "executive"], "internal"),

    ("legal", "legal_nda", "Non-Disclosure Agreement",
     "Confidential business information must not be shared with unauthorized external parties. Disclosure requires appropriate authorization and contractual protection.",
     ["legal_counsel", "executive"], "confidential"),

    ("legal", "legal_ip", "Intellectual Property Policy",
     "Work created by employees within their assigned responsibilities must be handled according to company intellectual property agreements.",
     ["legal_counsel", "executive"], "confidential"),

    ("legal", "legal_retention", "Document Retention Policy",
     "Business records must be retained according to applicable legal and regulatory requirements. Legal holds suspend normal deletion schedules.",
     ["employee", "legal_counsel", "executive"], "internal"),

    ("legal", "legal_litigation", "Legal Risk Assessment",
     "Potential litigation risks must be escalated to legal counsel. Case assessments, legal strategy and privileged communications are restricted.",
     ["legal_counsel", "executive"], "restricted"),
]


def generate_documents():
    count = 0

    for department, doc_id, title, content, roles, sensitivity in DOCUMENTS:
        folder = DATA_DIR / department
        folder.mkdir(parents=True, exist_ok=True)

        role_text = ", ".join(roles)

        document = f"""---
doc_id: {doc_id}
title: {title}
department: {department}
allowed_roles: [{role_text}]
sensitivity: {sensitivity}
---

# {title}

{content}
"""

        file_path = folder / f"{doc_id}.md"
        file_path.write_text(document, encoding="utf-8")

        count += 1

    print(f"Successfully generated {count} documents.")

    for department in ["hr", "finance", "engineering", "legal"]:
        total = len(list((DATA_DIR / department).glob("*.md")))
        print(f"{department.title()}: {total} documents")


if __name__ == "__main__":
    generate_documents()
