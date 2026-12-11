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


def sentences(text):
    return re.split(r'(?<=[.!?])\s+', visible_text(text).lower())


def measured_citation_problems(text):
    """Check the two witnessed assertions in L04-C-0004 against their own trailing citations."""
    graph = re.compile(r'standalone knngraph\.bruteforce (?:completes in|cannot be cancelled by starting in) '
                       r'an already-cancelled task (?:for (?:both )?|on (?:the tested )?)'
                       r'(?:euclidean and cosine|cosine and euclidean) graphs')
    entry = 'operations.umap checks task cancellation and throws cancellationerror'
    graph_results, entry_results = [], []
    for sentence in sentences(text):
        fact, _, references = sentence.removesuffix('.').partition(' (')
        cited = set(references.removesuffix(')').split(' and ')) if references.endswith(')') else set()
        if graph.fullmatch(fact):
            graph_results.append(cited == {name.lower() for name in GRAPH_TESTS.values()})
        elif fact == entry:
            entry_results.append(cited == {ENTRY_TEST.lower()})
    if not graph_results or not all(graph_results):
        yield 'cite the Euclidean and cosine graph tests on the standalone KNNGraph.bruteForce completion claim'
    if not entry_results or not all(entry_results):
        yield 'cite the entry cancellation test on the Operations.umap CancellationError claim'


def unsupported_denials(text):
    for sentence in sentences(text):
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
