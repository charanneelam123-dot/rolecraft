import unittest
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from app import app, retrieve, split_evidence, title_matches


class AppTests(unittest.TestCase):
    def test_related_titles_and_unrelated_titles(self):
        self.assertTrue(title_matches('Senior Machine Learning Engineer', 'AI Engineer'))
        self.assertFalse(title_matches('Data Engineer', 'AI Engineer'))
        self.assertTrue(title_matches('AI Engineer, Research', 'AI Engineer'))

    def test_retrieval_ranks_matching_evidence(self):
        chunks = split_evidence('Built a Python search service.\n\nManaged a retail shop.', 'resume')
        self.assertEqual(retrieve(chunks, 'Python search', 1)[0]['id'], 'resume-1')

    def test_analysis_returns_evidence_and_flags_unknown_citation(self):
        provider = httpx.Response(200, json={'choices': [{'message': {'content': 'Python experience [resume-1]. Other [job-99].'}}]}, request=httpx.Request('POST', 'https://example.test'))
        with patch.dict('os.environ', {'LLM_API_KEY': 'test-key'}), patch('httpx.AsyncClient.post', new=AsyncMock(return_value=provider)):
            response = TestClient(app).post('/api/analyze', json={'resume': 'Built Python services and search applications. ' * 3, 'job': 'Seeking a Python engineer to build search services. ' * 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['unknown_citations'], ['job-99'])
        self.assertTrue(response.json()['evidence'])

    def test_analysis_requires_configuration(self):
        with patch.dict('os.environ', {}, clear=True):
            response = TestClient(app).post('/api/analyze', json={'resume': 'Experience with Python and building software. ' * 3, 'job': 'Seeking an engineer with Python and software experience. ' * 3})
        self.assertEqual(response.status_code, 503)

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


if __name__ == '__main__':
    unittest.main()
