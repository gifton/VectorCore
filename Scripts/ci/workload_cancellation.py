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
STANDALONE_GRAPH = re.compile(
    r'standalone knngraph\.bruteforce (?:completes in|cannot be cancell?ed by starting in) an already-cancelled task '
    r'(?:for (?:both )?|on (?:the tested )?)(?P<metrics>euclidean(?: and cosine)?|cosine(?: and euclidean)?) graphs?')
UNVERIFIED_PCA = re.compile(
    r'standalone (?:pca|pcamodel\.(?:fit(?: and (?:pcamodel\.)?transform)?|transform))(?: calls)? '
    r'(?:cannot be cancell?ed|(?:is|are) (?:not cancell?able|uncancell?able)|'
    r'(?:provides?|has|have) no (?:task[- ])?cancellation (?:checkpoints?|contract)) '
    r'\(unverified for standalone pca calls\)\.?')


def visible_text(text):
    """Read inline Markdown labels, code and emphasis without changing ledger fingerprints."""
    labels = re.sub(r'\[([^]]+)\]\([^)]*\)', r'\1', text)
    return re.sub(r'(?<!\w)_+|_+(?!\w)', '', labels.replace('`', '').replace('*', ''))


def sentences(text):
    return re.split(r'(?<=[.!?])\s+', visible_text(text).lower())


def cited_fact(sentence):
    fact, _, references = sentence.removesuffix('.').partition(' (')
    cited = set(references[:-1].split(' and ')) if references.endswith(')') else set()
    return fact, cited


def graph_witnesses(fact):
    match = STANDALONE_GRAPH.fullmatch(fact)
    return {GRAPH_TESTS[m].lower() for m in match['metrics'].split(' and ')} if match else set()


def measured_citation_problems(text):
    """Check the two witnessed assertions in L04-C-0004 against their own trailing citations."""
    both_graph_tests = {name.lower() for name in GRAPH_TESTS.values()}
    entry = 'operations.umap checks task cancellation and throws cancellationerror'
    graph_results, entry_results = [], []
    for sentence in sentences(text):
        fact, cited = cited_fact(sentence)
        if graph_witnesses(fact) == both_graph_tests:
            graph_results.append(cited == both_graph_tests)
        elif fact == entry:
            entry_results.append(cited == {ENTRY_TEST.lower()})
    if not graph_results or not all(graph_results):
        yield 'cite the Euclidean and cosine graph tests on the standalone KNNGraph.bruteForce completion claim'
    if not entry_results or not all(entry_results):
        yield 'cite the entry cancellation test on the Operations.umap CancellationError claim'


def unsupported_denials(text):
    for sentence in sentences(text):
        if DENIAL.search(sentence) and not UNVERIFIED_PCA.fullmatch(sentence):
            fact, cited = cited_fact(sentence)
            if not cited or cited != graph_witnesses(fact):
                yield sentence
