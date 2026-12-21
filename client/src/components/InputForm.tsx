import { useState, type FormEvent } from 'react';
import { AlertCircle, Briefcase, CheckCircle2, RotateCcw } from 'lucide-react';
import {
  DEFAULT_ON_FILE_OPTIONS,
  FIELD_DESCRIPTIONS,
  FIELD_LABELS,
  LOAN_GRADE_OPTIONS,
  LOAN_INTENT_OPTIONS,
  NUMERICAL_FEATURE_RANGES,
  PERSON_HOME_OWNERSHIP_OPTIONS,
  SAMPLE_CUSTOMER,
  validateCustomerFormFieldErrors,
  type AppMode,
  type CustomerRiskRequest,
} from '../../../shared/creditRiskSchema';
import { Button } from './ui/Button';
import { Card, CardHeader } from './ui/Card';
import { InfoTooltip } from './ui/Tooltip';

interface InputFormProps {
  onSubmit: (customer: CustomerRiskRequest) => Promise<void> | void;
  isSubmitting: boolean;
  activeMode: AppMode;
  onResetResult?: () => void;
}

type FieldErrors = Partial<Record<keyof CustomerRiskRequest, string>>;

export function InputForm({
  onSubmit,
  isSubmitting,
  activeMode,
  onResetResult,
}: InputFormProps) {
  const [values, setValues] = useState<CustomerRiskRequest>({ ...SAMPLE_CUSTOMER });
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});

  const setNumber = (field: keyof CustomerRiskRequest, raw: string) => {
    setValues((prev) => ({ ...prev, [field]: raw.trim() === '' ? Number.NaN : Number(raw) }));
  };

  const setEnum = (field: keyof CustomerRiskRequest, raw: string) => {
    setValues((prev) => ({ ...prev, [field]: raw } as CustomerRiskRequest));
  };

  const handleReset = () => {
    setValues({ ...SAMPLE_CUSTOMER });
    setFieldErrors({});
    onResetResult?.();
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (isSubmitting) return;

    const errors = validateCustomerFormFieldErrors(values);
    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors);
      return;
    }

    setFieldErrors({});
    await onSubmit(values);
  };

  const inputClass = (hasError: boolean) =>
    `w-full min-w-0 min-h-10 rounded-lg border px-3 py-2 text-sm text-slate-900 tabular-nums transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-[#1D4ED8] ${
      hasError
        ? 'border-[#B91C1C] bg-[#FEF2F2]/40'
        : 'border-slate-300 bg-white hover:border-slate-400'
    }`;

  const errorCount = Object.keys(fieldErrors).length;

  const numberField = (
    field: keyof CustomerRiskRequest,
    label: string,
    hint: string,
    step: number | 'any',
    helpLabel: string
  ) => {
    const error = fieldErrors[field];
    const range = NUMERICAL_FEATURE_RANGES[field as keyof typeof NUMERICAL_FEATURE_RANGES];
    const id = String(field);
    return (
      <div className="min-w-0">
        <div className="flex items-center justify-between gap-1 mb-1.5">
          <label htmlFor={id} className="text-xs font-medium text-slate-700">
            {label} <span className="text-[#B91C1C]">*</span>
          </label>
          <InfoTooltip text={FIELD_DESCRIPTIONS[id] ?? hint} label={helpLabel} />
        </div>
        <input
          id={id}
          name={id}
          type="number"
          required
          min={range?.[0]}
          max={range?.[1]}
          step={step}
          value={Number.isFinite(values[field] as number) ? String(values[field]) : ''}
          onChange={(e) => setNumber(field, e.target.value)}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? `${id}_error` : `${id}_hint`}
          className={inputClass(Boolean(error))}
          disabled={isSubmitting}
        />
        {error ? (
          <p id={`${id}_error`} className="text-xs text-[#B91C1C] mt-1">
            {error}
          </p>
        ) : (
          <p id={`${id}_hint`} className="text-xs text-slate-500 mt-1">
            {hint}
          </p>
        )}
      </div>
    );
  };

  const selectField = (
    field: keyof CustomerRiskRequest,
    options: readonly string[],
    hint: string,
    helpLabel: string,
    formatOption?: (option: string) => string
  ) => {
    const error = fieldErrors[field];
    const id = String(field);
    return (
      <div className="min-w-0">
        <div className="flex items-center justify-between gap-1 mb-1.5">
          <label htmlFor={id} className="text-xs font-medium text-slate-700">
            {FIELD_LABELS[id] ?? id} <span className="text-[#B91C1C]">*</span>
          </label>
          <InfoTooltip text={FIELD_DESCRIPTIONS[id] ?? hint} label={helpLabel} />
        </div>
        <select
          id={id}
          name={id}
          required
          value={String(values[field])}
          onChange={(e) => setEnum(field, e.target.value)}
          aria-invalid={Boolean(error)}
          className={inputClass(Boolean(error))}
          disabled={isSubmitting}
        >
          {options.map((option) => (
            <option key={option} value={option}>
              {formatOption ? formatOption(option) : option}
            </option>
          ))}
        </select>
        {error ? (
          <p className="text-xs text-[#B91C1C] mt-1">
            {error}
          </p>
        ) : (
          <p className="text-xs text-slate-500 mt-1">{hint}</p>
        )}
      </div>
    );
  };

  const sectionHeading = (number: number, title: string, description: string, id: string) => (
    <div className="mb-3 pb-2 border-b border-slate-100">
      <h3 id={id} className="text-sm font-semibold text-slate-900">
        {number}. {title}
      </h3>
      <p className="text-xs text-slate-500 mt-0.5">{description}</p>
    </div>
  );

  return (
    <Card>
      <CardHeader
        title="Applicant Risk Assessment Inputs"
        subtitle="Exact 11 raw input features required by the Python FastAPI prediction schema."
        action={
          <Button variant="secondary" size="sm" onClick={handleReset} disabled={isSubmitting}>
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Reset to Canonical Sample</span>
          </Button>
        }
      />

      <form onSubmit={handleSubmit} className="p-5 sm:p-6 space-y-6" noValidate aria-busy={isSubmitting}>
        <section aria-labelledby="group-personal">
          {sectionHeading(
            1,
            'Personal Information',
            'Core applicant demographics, income, and residential status.',
            'group-personal'
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {numberField('person_age', FIELD_LABELS.person_age, 'Integer: 18â€“120 years', 1, 'Help for Applicant Age')}
            {numberField('person_income', FIELD_LABELS.person_income, 'Range: 1â€“10,000,000', 'any', 'Help for Annual Income')}
            {selectField(
              'person_home_ownership',
              PERSON_HOME_OWNERSHIP_OPTIONS,
              'MORTGAGE / OTHER / OWN / RENT',
              'Help for Home Ownership'
            )}
          </div>
        </section>

        <section aria-labelledby="group-employment">
          {sectionHeading(
            2,
            'Employment Information',
            'Employment stability is assessed with income, loan size, and repayment burden.',
            'group-employment'
          )}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {numberField(
              'person_emp_length',
              'Employment Length (years)',
              'Range: 0â€“60 years',
              0.5,
              'Help for Employment Length'
            )}
            <div className="min-w-0 rounded-lg border border-[#E2E8F0] bg-white p-3">
              <div className="text-xs font-semibold text-slate-500">Employment context</div>
              <p className="flex items-start gap-2 text-xs text-slate-600 mt-1 leading-relaxed">
                <Briefcase className="w-4 h-4 text-[#1D4ED8] shrink-0 mt-0.5" aria-hidden="true" />
                Employment history is assessed together with income, loan size, and repayment burden.
              </p>
            </div>
            <div className="min-w-0 rounded-lg border border-[#BBF7D0] bg-[#F0FDF4] p-3">
              <div className="text-xs font-semibold text-slate-500">Validation</div>
              <p className="flex items-start gap-2 text-xs text-[#065F46] mt-1 leading-relaxed">
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                Required numeric values are checked before submission.
              </p>
            </div>
          </div>
        </section>

        <section aria-labelledby="group-loan">
          {sectionHeading(
            3,
            'Loan Information',
            'Requested facility amount, pricing, debt burden, and credit history tenure.',
            'group-loan'
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {numberField('loan_amnt', FIELD_LABELS.loan_amnt, 'Range: 1â€“1,000,000', 'any', 'Help for Loan Amount')}
            {numberField('loan_int_rate', 'Annual Interest Rate (%)', 'Range: 0.01â€“100.00%', 0.01, 'Help for Annual Interest Rate')}
            {numberField(
              'loan_percent_income',
              FIELD_LABELS.loan_percent_income,
              'Decimal ratio: 0.00â€“10.00 (e.g., 0.22 = 22%)',
              0.01,
              'Help for Loan Percent Income'
            )}
            {numberField(
              'cb_person_cred_hist_length',
              'Credit History Length (years)',
              'Integer: 0â€“100 years',
              1,
              'Help for Credit History Length'
            )}
          </div>
        </section>

        <section aria-labelledby="group-additional">
          {sectionHeading(
            4,
            'Additional Loan Information',
            'Stated purpose, assigned credit grade, and historical default indicator.',
            'group-additional'
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
            {selectField(
              'loan_intent',
              LOAN_INTENT_OPTIONS,
              '6 supported loan purposes',
              'Help for Loan Intent'
            )}
            {selectField(
              'loan_grade',
              LOAN_GRADE_OPTIONS,
              'Grades A through F',
              'Help for Loan Grade',
              (option) => `Grade ${option}`
            )}
            {selectField(
              'cb_person_default_on_file',
              DEFAULT_ON_FILE_OPTIONS,
              'Valid API categories: N, Y',
              'Help for Default on File',
              (option) => (option === 'N' ? 'N (No prior default)' : 'Y (Prior default on file)')
            )}
          </div>
        </section>

        {errorCount > 0 && (
          <div
            role="alert"
            className="rounded-lg border border-[#FECACA] bg-[#FEF2F2] px-4 py-3 flex items-start gap-2.5 text-sm text-[#991B1B]"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
            <span>
              Validation failed for {errorCount} field{errorCount > 1 ? 's' : ''}. Correct the
              highlighted inputs before submitting.
            </span>
          </div>
        )}

        <div className="pt-2 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="text-xs text-slate-500">
            {activeMode === 'LIVE' && 'LIVE mode: submits directly via Express BFF to FastAPI /predict.'}
            {activeMode === 'DEMO' &&
              'DEMO mode: canonical sample returns documented score; custom inputs show schema validation only.'}
            {activeMode === 'UNAVAILABLE' &&
              'UNAVAILABLE mode: live prediction submission is blocked until FastAPI is ready.'}
          </div>
          <Button
            type="submit"
            variant="primary"
            size="lg"
            disabled={isSubmitting || activeMode === 'UNAVAILABLE'}
            className="crs-primary-button"
          >
            {isSubmitting
              ? 'Evaluating Risk...'
              : activeMode === 'DEMO'
                ? 'Run Demo Preview'
                : 'Predict Credit Risk'}
          </Button>
        </div>
      </form>
    </Card>
  );
}
