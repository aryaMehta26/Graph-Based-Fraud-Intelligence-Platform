export type SelectedTransaction = Record<string, unknown> & {
  Timestamp?: string;
  src_acct?: string;
  dst_acct?: string;
  txn_id?: string;
};

const TRANSACTION_KEY = 'aml:selected-transaction';
const ACCOUNT_KEY = 'aml:selected-account';
const CASE_KEY = 'aml:selected-case';

export function saveContext(transaction?: SelectedTransaction | null, account?: string | null, caseId?: string | null) {
  if (transaction) localStorage.setItem(TRANSACTION_KEY, JSON.stringify(transaction));
  if (account) localStorage.setItem(ACCOUNT_KEY, account);
  if (caseId) localStorage.setItem(CASE_KEY, caseId);
}

export function loadTransaction(): SelectedTransaction | null {
  try { return JSON.parse(localStorage.getItem(TRANSACTION_KEY) || 'null') as SelectedTransaction | null; } catch { return null; }
}

export function loadAccount(): string {
  return localStorage.getItem(ACCOUNT_KEY) || '';
}

export function loadCaseId(): string {
  return localStorage.getItem(CASE_KEY) || '';
}

export function go(page: string, transaction?: SelectedTransaction | null, account?: string | null, caseId?: string | null) {
  saveContext(transaction, account, caseId);
  // Legacy pages remain addressable, while compatible alerts land in the shared
  // case workspace and older/unmatched artifacts keep their selected context.
  const target = page === 'llm' || page === 'v3' ? 'cases' : page;
  const isV3Case = Boolean(caseId && /^(live_|val_|test_)/.test(caseId));
  if (target === 'cases' && caseId && !caseId.startsWith('account-') && isV3Case) {
    window.location.hash = `#/cases/${encodeURIComponent(caseId)}/overview`;
  } else if (target === 'cases' && page !== 'cases' && caseId && !caseId.startsWith('account-')) {
    // Saved 298A reports and unmatched live rows do not exist in the v3 queue.
    // Keep those links useful by sending them to the legacy live/saved investigator,
    // which reads the selected transaction from the same saved context.
    window.location.hash = '#/llm';
  } else {
    window.location.hash = `#/${target}`;
  }
}
