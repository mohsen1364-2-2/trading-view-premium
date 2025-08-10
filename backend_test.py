import requests
import sys
import json
from datetime import datetime

class AIFinancialAnalyzerTester:
    def __init__(self, base_url="https://77df44bf-b2f6-4a23-abb4-7267f7473f2e.preview.emergentagent.com"):
        self.base_url = base_url
        self.tests_run = 0
        self.tests_passed = 0
        self.recommendation_id = None

    def run_test(self, name, method, endpoint, expected_status, data=None, params=None):
        """Run a single API test"""
        url = f"{self.base_url}/{endpoint}"
        headers = {'Content-Type': 'application/json'}

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers, params=params, timeout=30)
            elif method == 'POST':
                response = requests.post(url, json=data, headers=headers, params=params, timeout=30)

            print(f"   Status Code: {response.status_code}")
            
            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ Passed - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    print(f"   Response keys: {list(response_data.keys()) if isinstance(response_data, dict) else 'Non-dict response'}")
                    return True, response_data
                except:
                    return True, response.text
            else:
                print(f"❌ Failed - Expected {expected_status}, got {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"   Error: {error_data}")
                except:
                    print(f"   Error text: {response.text}")
                return False, {}

        except requests.exceptions.Timeout:
            print(f"❌ Failed - Request timeout (30s)")
            return False, {}
        except Exception as e:
            print(f"❌ Failed - Error: {str(e)}")
            return False, {}

    def test_get_models(self):
        """Test GET /api/models endpoint"""
        success, response = self.run_test(
            "Get Available Models",
            "GET",
            "api/models",
            200
        )
        
        if success and isinstance(response, dict) and 'models' in response:
            models = response['models']
            print(f"   Found {len(models)} models: {[m.get('name', 'Unknown') for m in models]}")
            return True
        return False

    def test_recommend_model(self):
        """Test POST /api/recommend-model endpoint"""
        test_data = {
            "model_type": "LSTM",
            "market_type": "stocks",
            "prediction_horizon": 30,
            "features": ["Close", "Volume", "sma_20", "rsi"],
            "data_period": "1y"
        }
        
        success, response = self.run_test(
            "Get Model Recommendation",
            "POST",
            "api/recommend-model",
            200,
            data=test_data
        )
        
        if success and isinstance(response, dict):
            if 'recommendation' in response and 'id' in response:
                self.recommendation_id = response['id']
                print(f"   Recommendation ID: {self.recommendation_id}")
                print(f"   Recommendation preview: {str(response['recommendation'])[:100]}...")
                return True
        return False

    def test_prepare_data(self):
        """Test POST /api/prepare-data endpoint"""
        params = {
            'symbol': 'AAPL',
            'period': '1y',
            'features': 'Close,Volume,sma_20,rsi'
        }
        
        success, response = self.run_test(
            "Prepare Market Data",
            "POST",
            "api/prepare-data",
            200,
            params=params
        )
        
        if success and isinstance(response, dict):
            if 'data_points' in response and 'features' in response:
                print(f"   Data points: {response['data_points']}")
                print(f"   Features: {response['features']}")
                return True
        return False

    def test_train_model(self):
        """Test POST /api/train-model endpoint"""
        test_data = {
            "symbol": "AAPL",
            "model_configuration": {
                "model_type": "LSTM",
                "layers": 2,
                "units": 50
            },
            "training_params": {
                "epochs": 100,
                "batch_size": 32,
                "validation_split": 0.2
            }
        }
        
        success, response = self.run_test(
            "Start Model Training",
            "POST",
            "api/train-model",
            200,
            data=test_data
        )
        
        if success and isinstance(response, dict):
            if 'training_id' in response and 'status' in response:
                training_id = response['training_id']
                print(f"   Training ID: {training_id}")
                print(f"   Status: {response['status']}")
                
                # Test training status endpoint
                return self.test_training_status(training_id)
        return False

    def test_training_status(self, training_id):
        """Test GET /api/training-status/{training_id} endpoint"""
        success, response = self.run_test(
            "Get Training Status",
            "GET",
            f"api/training-status/{training_id}",
            200
        )
        
        if success and isinstance(response, dict):
            if 'progress' in response and 'status' in response:
                print(f"   Progress: {response['progress']}%")
                print(f"   Status: {response['status']}")
                return True
        return False

    def test_get_recommendations(self):
        """Test GET /api/recommendations endpoint"""
        success, response = self.run_test(
            "Get Recent Recommendations",
            "GET",
            "api/recommendations",
            200
        )
        
        if success and isinstance(response, dict) and 'recommendations' in response:
            recommendations = response['recommendations']
            print(f"   Found {len(recommendations)} recommendations")
            return True
        return False

    def test_invalid_endpoints(self):
        """Test error handling with invalid requests"""
        print(f"\n🔍 Testing Error Handling...")
        
        # Test invalid model recommendation
        invalid_data = {
            "model_type": "",  # Empty model type
            "market_type": "invalid_market",
            "prediction_horizon": -1,  # Invalid horizon
            "features": [],
            "data_period": "invalid_period"
        }
        
        success, response = self.run_test(
            "Invalid Model Recommendation",
            "POST",
            "api/recommend-model",
            500,  # Expecting error
            data=invalid_data
        )
        
        # Test invalid symbol for data preparation
        success2, response2 = self.run_test(
            "Invalid Symbol Data Preparation",
            "POST",
            "api/prepare-data",
            400,  # Expecting error
            params={'symbol': 'INVALID_SYMBOL_123', 'period': '1y'}
        )
        
        return success or success2  # At least one should fail as expected

def main():
    print("🚀 Starting AI Financial Market Analyzer Backend Tests")
    print("=" * 60)
    
    tester = AIFinancialAnalyzerTester()
    
    # Run all tests
    tests = [
        tester.test_get_models,
        tester.test_recommend_model,
        tester.test_prepare_data,
        tester.test_train_model,
        tester.test_get_recommendations,
        tester.test_invalid_endpoints
    ]
    
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"❌ Test failed with exception: {str(e)}")
    
    # Print final results
    print("\n" + "=" * 60)
    print(f"📊 Final Results:")
    print(f"   Tests Run: {tester.tests_run}")
    print(f"   Tests Passed: {tester.tests_passed}")
    print(f"   Success Rate: {(tester.tests_passed/tester.tests_run*100):.1f}%" if tester.tests_run > 0 else "No tests run")
    
    if tester.tests_passed == tester.tests_run:
        print("🎉 All tests passed!")
        return 0
    else:
        print("⚠️  Some tests failed - check logs above")
        return 1

if __name__ == "__main__":
    sys.exit(main())