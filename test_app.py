import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from app import app, cited_ids, retrieve, split_evidence, title_matches


class AppTests(unittest.TestCase):
    def test_citation_groups_and_unknown_ids(self):
        self.assertEqual(cited_ids('Evidence [resume-1, job-2] and [job-99]. Ignore [resume-3 is prose].'), {'resume-1', 'job-2', 'job-99'})

    def test_related_titles_and_unrelated_titles(self):
        self.assertTrue(title_matches('Senior Machine Learning Engineer', 'AI Engineer'))
        self.assertFalse(title_matches('Data Engineer', 'AI Engineer'))
        self.assertTrue(title_matches('AI Engineer, Research', 'AI Engineer'))

    def test_retrieval_ranks_matching_evidence(self):
        chunks = split_evidence('Built a Python search service.\n\nManaged a retail shop.', 'resume')
        self.assertEqual(retrieve(chunks, 'Python search', 1)[0]['id'], 'resume-1')

    def test_analysis_returns_evidence_and_flags_unknown_citation(self):
        provider = httpx.Response(200, json={'choices': [{'message': {'content': 'Python experience [resume-1]. Other [job-99].'}}]}, request=httpx.Request('POST', 'https://example.test'))
        with patch.dict('os.environ', {'LLM_API_KEY': 'test-key', 'APP_ACCESS_TOKEN': 'test-password'}), patch('httpx.AsyncClient.post', new=AsyncMock(return_value=provider)):
            response = TestClient(app).post('/api/analyze', headers={'x-app-token': 'test-password'}, json={'resume': 'Built Python services and search applications. ' * 3, 'job': 'Seeking a Python engineer to build search services. ' * 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['unknown_citations'], ['job-99'])
        self.assertTrue(response.json()['evidence'])

    def test_quick_analysis_returns_audited_answer(self):
        req = httpx.Request('POST', 'https://example.test')
        draft = httpx.Response(200, json={'choices': [{'message': {'content': 'I deployed to production [resume-1].'}}]}, request=req)
        corrected = httpx.Response(200, json={'choices': [{'message': {'content': 'I deployed applications [resume-1].'}}]}, request=req)
        with patch.dict('os.environ', {'LLM_API_KEY': 'test-key', 'APP_ACCESS_TOKEN': 'secret'}), patch('httpx.AsyncClient.post', new=AsyncMock(side_effect=[draft, corrected])) as send:
            response = TestClient(app).post('/api/analyze', headers={'x-app-token': 'secret'}, json={'resume': 'Deployed applications using cloud services. ' * 3, 'job': 'Seeking an engineer with cloud deployment experience. ' * 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['answer'], 'I deployed applications [resume-1].')
        self.assertEqual(send.await_count, 2)

    def test_analysis_requires_configuration(self):
        with patch.dict('os.environ', {}, clear=True):
            response = TestClient(app).post('/api/analyze', json={'resume': 'Experience with Python and building software. ' * 3, 'job': 'Seeking an engineer with Python and software experience. ' * 3})
        self.assertEqual(response.status_code, 503)

    def test_provider_requires_access_password(self):
        with patch.dict('os.environ', {'LLM_API_KEY': 'test-key', 'APP_ACCESS_TOKEN': 'secret'}):
            response = TestClient(app).post('/api/agent', json={'resume': 'Python experience. ' * 5, 'job': 'Python engineer role. ' * 5})
        self.assertEqual(response.status_code, 401)

    def test_agent_executes_bounded_evidence_tools(self):
        call = {'id': 'call-1', 'type': 'function', 'function': {'name': 'search_evidence', 'arguments': '{"source":"resume","query":"Python"}'}}
        req = httpx.Request('POST', 'https://example.test')
        first = httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': None, 'tool_calls': [call]}}]}, request=req)
        second = httpx.Response(200, json={'choices': [{'message': {'role': 'assistant', 'content': 'Python work [resume-1, job-99].'}}]}, request=req)
        with patch.dict('os.environ', {'LLM_API_KEY': 'test-key', 'APP_ACCESS_TOKEN': 'secret'}), patch('httpx.AsyncClient.post', new=AsyncMock(side_effect=[first, second, second])):
            response = TestClient(app).post('/api/agent', headers={'x-app-token': 'secret'}, json={'resume': 'Python experience. ' * 5, 'job': 'Python engineer role. ' * 5})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['trace'][0]['source'], 'resume')
        self.assertTrue(response.json()['has_citations'])
        self.assertEqual(response.json()['unknown_citations'], ['job-99'])

    def test_job_search_filters_and_reports_failed_boards(self):
        async def fake_get(client, url):
            if '/anthropic/' in url:
                return httpx.Response(200, json={'jobs': [{'id': 12, 'title': 'AI Engineer', 'location': {'name': 'Remote US'}, 'absolute_url': 'https://example.com/job/12'}]}, request=httpx.Request('GET', url))
            return httpx.Response(503, request=httpx.Request('GET', url))
        with patch('httpx.AsyncClient.get', new=fake_get):
            response = TestClient(app).get('/api/jobs?q=engineer&location=remote')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['jobs'][0]['id'], 'Anthropic:12')
        self.assertIn('Stripe', response.json()['unavailable'])

    def test_job_details_strip_html_and_reject_unknown_employer(self):
        result = httpx.Response(200, json={'title': 'AI Engineer', 'content': '&lt;p&gt;Build AI tools&lt;/p&gt;&lt;script&gt;bad()&lt;/script&gt;'}, request=httpx.Request('GET', 'https://example.test'))
        with patch('httpx.AsyncClient.get', new=AsyncMock(return_value=result)):
            response = TestClient(app).get('/api/job-detail', params={'company': 'Anthropic', 'job_id': 12})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['description'], 'Build AI tools')
        self.assertEqual(TestClient(app).get('/api/job-detail', params={'company': 'Unknown', 'job_id': 12}).status_code, 404)


if __name__ == '__main__':
    unittest.main()

