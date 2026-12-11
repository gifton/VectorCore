"""Cancellation assertions and witnesses in the reviewed workload documents."""
import re

ENTRY_TEST = 'UMAPCancellationTests.entryCancellationPrecedesWorkAndValidation'
GRAPH_TESTS = {
    'euclidean': 'UMAPCancellationTests.standaloneGraphBuilderRetainsCancelledTaskBehavior',
    'cosine': 'UMAPMetricTests.standaloneCosineRunsInCancelledTask',
}
WORKLOAD_TESTS = (ENTRY_TEST, *GRAPH_TESTS.values())
DENIAL = re.compile(r"\b(?:cannot be cancell?ed|(?:is|are) (?:not cancell?able|uncancell?able)|"
                    r"(?<!had )no (?:task[- ])?cancellation|without (?:task[- ])?cancellation)\b"
                    r"(?!\s+(?:deadline|latency bound)\b)")


def visible_text(text):
    """Read inline Markdown labels, code and emphasis without changing ledger fingerprints."""
    labels = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', text)
    return re.sub(r'(?<!\w)_+|_+(?!\w)', '', labels.replace('`', '').replace('*', ''))


def unsupported_denials(text):
    text = visible_text(text).lower()
    for sentence in re.split(r'(?<=[.!?])\s+', text):
        for denial in DENIAL.finditer(sentence):
            subject = sentence[:denial.start()].strip()
            if (re.fullmatch(r'standalone (?:pca|pcamodel\.fit(?: and (?:pcamodel\.)?transform)?)'
                             r'(?: (?:calls|provide|have))?', subject)
                    and '(unverified for standalone pca calls)' in sentence):
                continue
            if re.fullmatch(r'(?:standalone )?knngraph\.bruteforce(?: (?:has|runs))?', subject):
                metrics = [metric for metric in GRAPH_TESTS if re.search(rf'\b{metric}\b', sentence)]
                if ('already-cancelled task' in sentence and metrics and
                        all(re.search(rf'\b{re.escape(GRAPH_TESTS[m].lower())}\b', sentence) for m in metrics)):
                    continue
            yield sentence
            break
