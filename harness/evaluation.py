"""Conservative, visible-test summaries for paired coding-agent evaluations."""
import re


def pytest_counts(output):
    output = re.sub(r'\x1b\[[0-9;]*m', '', output)
    for line in reversed(output.splitlines()):
        matches = re.findall(r'\b(\d+) (passed|failed|skipped|errors?|xfailed|xpassed)\b', line)
        if matches:
            counts = {kind: 0 for kind in ('passed', 'failed', 'skipped', 'error', 'xfailed', 'xpassed')}
            for count, kind in matches:
                counts['error' if kind == 'errors' else kind] += int(count)
            return counts
    return None


def compare_pair(conditions):
    """Report observed improvement, never infer fixes from infrastructure errors."""
    arms = {}
    for name in ('without_gatekeeper', 'with_gatekeeper'):
        r = conditions.get(name, {})
        before = r.get('baseline', {}).get('counts')
        after = r.get('tests', {}).get('fail_to_pass', {}).get('counts')
        p2p = r.get('tests', {}).get('pass_to_pass', {}).get('passed')
        valid = bool(before and after and before['failed'] > 0 and not before['error']
                     and not after['error'] and r.get('protected_tests_unchanged')
                     and p2p and not r.get('infrastructure_error')
                     and r.get('termination_reason') not in ('protocol_failure', 'budget_exhausted'))
        gain = after['passed'] - before['passed'] if valid else None
        arms[name] = dict(fix_level=('entirely_fixed' if valid and r.get('status') == 'PASS' else
                                    'some_fixes' if valid and gain > 0 else
                                    'not_fixed' if valid else 'inconclusive'),
                          termination_reason=r.get('termination_reason'),
                          passing_cases=after['passed'] if after else None,
                          net_additional_passing_cases=gain, valid=valid)
    a, b = (arms[k] for k in ('without_gatekeeper', 'with_gatekeeper'))
    positive = None
    if a['valid'] and b['valid']:
        positive = b['fix_level'] == 'entirely_fixed' and a['fix_level'] != 'entirely_fixed'
        positive = positive or b['passing_cases'] > a['passing_cases']
        effect = ('positive: entirely fixed' if positive and b['fix_level'] == 'entirely_fixed' else
                  'positive: more test cases passing' if positive else
                  'negative: fewer test cases passing' if b['passing_cases'] < a['passing_cases'] else
                  'no observed correctness improvement')
    else:
        reasons = [f"{name}: {arm['termination_reason']}" for name, arm in arms.items()
                   if arm['termination_reason'] and arm['termination_reason'] != 'completed']
        effect = 'inconclusive: ' + ('; '.join(reasons) if reasons else
                                    'check environment, test protection, or test results')
    return dict(arms=arms, positive_effect=positive, effect=effect,
                limitation='Single paired run; partial fixes mean net passing F2P cases, not proven bug counts.')
