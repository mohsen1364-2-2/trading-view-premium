import React, { useState, useEffect } from 'react';
import './App.css';
import { Button } from './components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './components/ui/tabs';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './components/ui/select';
import { Input } from './components/ui/input';
import { Label } from './components/ui/label';
import { Badge } from './components/ui/badge';
import { Progress } from './components/ui/progress';
import { Textarea } from './components/ui/textarea';
import { Alert, AlertDescription } from './components/ui/alert';
import { 
  Brain, 
  TrendingUp, 
  Settings, 
  Database, 
  Play, 
  CheckCircle, 
  AlertCircle,
  BarChart3,
  Cpu,
  Zap,
  Target,
  Code,
  Activity
} from 'lucide-react';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;

function App() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState('');
  const [marketType, setMarketType] = useState('');
  const [predictionHorizon, setPredictionHorizon] = useState(30);
  const [features, setFeatures] = useState([]);
  const [dataPeriod, setDataPeriod] = useState('1y');
  const [symbol, setSymbol] = useState('AAPL');
  const [recommendation, setRecommendation] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [recentRecommendations, setRecentRecommendations] = useState([]);

  const availableFeatures = [
    'Close', 'Volume', 'returns', 'volatility', 'sma_20', 'sma_50', 
    'ema_12', 'ema_26', 'macd', 'rsi', 'bb_width', 'obv', 'trend'
  ];

  const marketTypes = [
    { value: 'stocks', label: 'Stocks/Equities' },
    { value: 'forex', label: 'Foreign Exchange' },
    { value: 'crypto', label: 'Cryptocurrency' },
    { value: 'commodities', label: 'Commodities' }
  ];

  useEffect(() => {
    fetchModels();
    fetchRecentRecommendations();
  }, []);

  const fetchModels = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/models`);
      const data = await response.json();
      setModels(data.models);
    } catch (error) {
      console.error('Error fetching models:', error);
    }
  };

  const fetchRecentRecommendations = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/recommendations`);
      const data = await response.json();
      setRecentRecommendations(data.recommendations);
    } catch (error) {
      console.error('Error fetching recommendations:', error);
    }
  };

  const handleFeatureToggle = (feature) => {
    setFeatures(prev => 
      prev.includes(feature) 
        ? prev.filter(f => f !== feature)
        : [...prev, feature]
    );
  };

  const getRecommendation = async () => {
    if (!selectedModel || !marketType) {
      alert('لطفاً مدل و نوع بازار را انتخاب کنید');
      return;
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/api/recommend-model`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model_type: selectedModel,
          market_type: marketType,
          prediction_horizon: predictionHorizon,
          features: features,
          data_period: dataPeriod
        })
      });

      const data = await response.json();
      setRecommendation(data.recommendation);
      fetchRecentRecommendations();
    } catch (error) {
      console.error('Error getting recommendation:', error);
      alert('خطا در دریافت پیشنهاد');
    } finally {
      setIsLoading(false);
    }
  };

  const prepareData = async () => {
    if (!symbol) {
      alert('لطفاً نماد بازار را وارد کنید');
      return;
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/api/prepare-data?symbol=${symbol}&period=${dataPeriod}&features=${features.join(',')}`, {
        method: 'POST'
      });

      const data = await response.json();
      alert(`داده‌ها آماده شد: ${data.data_points} نقطه داده`);
    } catch (error) {
      console.error('Error preparing data:', error);
      alert('خطا در آماده‌سازی داده‌ها');
    } finally {
      setIsLoading(false);
    }
  };

  const startTraining = async () => {
    if (!symbol || !selectedModel) {
      alert('لطفاً نماد و مدل را انتخاب کنید');
      return;
    }

    setIsLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/api/train-model`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          symbol: symbol,
          model_configuration: {
            model_type: selectedModel,
            ...JSON.parse(recommendation || '{}')
          },
          training_params: {
            epochs: 100,
            batch_size: 32,
            validation_split: 0.2
          }
        })
      });

      const data = await response.json();
      setTrainingStatus(data);
      alert('آموزش مدل شروع شد');
    } catch (error) {
      console.error('Error starting training:', error);
      alert('خطا در شروع آموزش');
    } finally {
      setIsLoading(false);
    }
  };

  const formatRecommendation = (rec) => {
    try {
      if (typeof rec === 'string') {
        // Try to extract JSON from the string
        const jsonMatch = rec.match(/\{[\s\S]*\}/);
        if (jsonMatch) {
          return JSON.parse(jsonMatch[0]);
        }
        return { raw: rec };
      }
      return rec;
    } catch (error) {
      return { raw: rec };
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-purple-950 to-slate-900">
      <div className="container mx-auto p-6">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Brain className="h-12 w-12 text-purple-400" />
            <h1 className="text-4xl font-bold text-white">AI Financial Market Analyzer</h1>
          </div>
          <p className="text-xl text-gray-300 max-w-3xl mx-auto">
            سیستم هوشمند تحلیل بازارهای مالی با پیشنهاد بهترین مدل‌های یادگیری عمیق
          </p>
        </div>

        <Tabs defaultValue="recommend" className="w-full">
          <TabsList className="grid w-full grid-cols-4 mb-8 bg-slate-800/50 backdrop-blur">
            <TabsTrigger value="recommend" className="data-[state=active]:bg-purple-600">
              <Target className="h-4 w-4 mr-2" />
              پیشنهاد مدل
            </TabsTrigger>
            <TabsTrigger value="data" className="data-[state=active]:bg-purple-600">
              <Database className="h-4 w-4 mr-2" />
              آماده‌سازی داده
            </TabsTrigger>
            <TabsTrigger value="train" className="data-[state=active]:bg-purple-600">
              <Play className="h-4 w-4 mr-2" />
              آموزش مدل
            </TabsTrigger>
            <TabsTrigger value="history" className="data-[state=active]:bg-purple-600">
              <Activity className="h-4 w-4 mr-2" />
              تاریخچه
            </TabsTrigger>
          </TabsList>

          {/* Model Recommendation Tab */}
          <TabsContent value="recommend">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <Card className="bg-slate-800/50 backdrop-blur border-slate-700">
                <CardHeader>
                  <CardTitle className="text-white flex items-center gap-2">
                    <Settings className="h-5 w-5 text-purple-400" />
                    تنظیمات مدل
                  </CardTitle>
                  <CardDescription className="text-gray-400">
                    مشخصات مدل و بازار مورد نظر را انتخاب کنید
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div>
                    <Label className="text-white mb-2 block">نوع مدل</Label>
                    <Select value={selectedModel} onValueChange={setSelectedModel}>
                      <SelectTrigger className="bg-slate-700 border-slate-600 text-white">
                        <SelectValue placeholder="انتخاب مدل" />
                      </SelectTrigger>
                      <SelectContent className="bg-slate-700 border-slate-600">
                        {models.map((model) => (
                          <SelectItem key={model.name} value={model.name} className="text-white">
                            <div className="flex items-center gap-2">
                              <Cpu className="h-4 w-4" />
                              {model.name} - {model.type}
                            </div>
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>

                  <div>
                    <Label className="text-white mb-2 block">نوع بازار</Label>
                    <Select value={marketType} onValueChange={setMarketType}>
                      <SelectTrigger className="bg-slate-700 border-slate-600 text-white">
                        <SelectValue placeholder="انتخاب بازار" />
                      </SelectTrigger>
                      <SelectContent className="bg-slate-700 border-slate-600">
                        {marketTypes.map((market) => (
                          <SelectItem key={market.value} value={market.value} className="text-white">
                            {market.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  </div>

                  <div>
                    <Label className="text-white mb-2 block">افق پیش‌بینی (روز)</Label>
                    <Input
                      type="number"
                      value={predictionHorizon}
                      onChange={(e) => setPredictionHorizon(parseInt(e.target.value))}
                      className="bg-slate-700 border-slate-600 text-white"
                    />
                  </div>

                  <div>
                    <Label className="text-white mb-2 block">دوره داده</Label>
                    <Select value={dataPeriod} onValueChange={setDataPeriod}>
                      <SelectTrigger className="bg-slate-700 border-slate-600 text-white">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent className="bg-slate-700 border-slate-600">
                        <SelectItem value="6mo" className="text-white">6 ماه</SelectItem>
                        <SelectItem value="1y" className="text-white">1 سال</SelectItem>
                        <SelectItem value="2y" className="text-white">2 سال</SelectItem>
                        <SelectItem value="5y" className="text-white">5 سال</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>

                  <div>
                    <Label className="text-white mb-2 block">ویژگی‌ها</Label>
                    <div className="grid grid-cols-2 gap-2">
                      {availableFeatures.map((feature) => (
                        <Badge
                          key={feature}
                          variant={features.includes(feature) ? "default" : "outline"}
                          className={`cursor-pointer transition-colors ${
                            features.includes(feature) 
                              ? 'bg-purple-600 text-white hover:bg-purple-700' 
                              : 'border-slate-600 text-gray-400 hover:border-purple-400'
                          }`}
                          onClick={() => handleFeatureToggle(feature)}
                        >
                          {feature}
                        </Badge>
                      ))}
                    </div>
                  </div>

                  <Button 
                    onClick={getRecommendation}
                    disabled={isLoading}
                    className="w-full bg-purple-600 hover:bg-purple-700 text-white"
                  >
                    {isLoading ? (
                      <div className="flex items-center gap-2">
                        <div className="animate-spin h-4 w-4 border-2 border-white border-t-transparent rounded-full"></div>
                        در حال پردازش...
                      </div>
                    ) : (
                      <div className="flex items-center gap-2">
                        <Zap className="h-4 w-4" />
                        دریافت پیشنهاد هوشمند
                      </div>
                    )}
                  </Button>
                </CardContent>
              </Card>

              {/* Recommendation Results */}
              <Card className="bg-slate-800/50 backdrop-blur border-slate-700">
                <CardHeader>
                  <CardTitle className="text-white flex items-center gap-2">
                    <Brain className="h-5 w-5 text-purple-400" />
                    پیشنهاد AI
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  {recommendation ? (
                    <div className="space-y-4">
                      <Alert className="bg-green-900/20 border-green-600">
                        <CheckCircle className="h-4 w-4" />
                        <AlertDescription className="text-green-400">
                          پیشنهاد هوشمند آماده شد
                        </AlertDescription>
                      </Alert>
                      <Textarea
                        value={typeof recommendation === 'string' ? recommendation : JSON.stringify(formatRecommendation(recommendation), null, 2)}
                        readOnly
                        className="bg-slate-900 border-slate-600 text-green-400 font-mono text-sm min-h-[400px]"
                      />
                    </div>
                  ) : (
                    <div className="text-center py-12 text-gray-400">
                      <Brain className="h-16 w-16 mx-auto mb-4 opacity-50" />
                      <p>هنوز پیشنهادی دریافت نشده است</p>
                      <p className="text-sm mt-2">لطفاً تنظیمات را انجام داده و پیشنهاد دریافت کنید</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          </TabsContent>

          {/* Data Preparation Tab */}
          <TabsContent value="data">
            <Card className="bg-slate-800/50 backdrop-blur border-slate-700">
              <CardHeader>
                <CardTitle className="text-white flex items-center gap-2">
                  <Database className="h-5 w-5 text-purple-400" />
                  آماده‌سازی داده‌ها
                </CardTitle>
                <CardDescription className="text-gray-400">
                  دریافت و پردازش داده‌های بازار مالی
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div>
                  <Label className="text-white mb-2 block">نماد (Symbol)</Label>
                  <Input
                    value={symbol}
                    onChange={(e) => setSymbol(e.target.value.toUpperCase())}
                    placeholder="مثال: AAPL, TSLA, BTC-USD"
                    className="bg-slate-700 border-slate-600 text-white"
                  />
                </div>

                <Button 
                  onClick={prepareData}
                  disabled={isLoading}
                  className="bg-blue-600 hover:bg-blue-700 text-white"
                >
                  {isLoading ? 'در حال پردازش...' : 'آماده‌سازی داده‌ها'}
                </Button>
              </CardContent>
            </Card>
          </TabsContent>

          {/* Training Tab */}
          <TabsContent value="train">
            <Card className="bg-slate-800/50 backdrop-blur border-slate-700">
              <CardHeader>
                <CardTitle className="text-white flex items-center gap-2">
                  <Play className="h-5 w-5 text-purple-400" />
                  آموزش مدل
                </CardTitle>
                <CardDescription className="text-gray-400">
                  شروع فرآیند آموزش مدل با پیکربندی پیشنهادی
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {trainingStatus && (
                  <Alert className="bg-blue-900/20 border-blue-600">
                    <Activity className="h-4 w-4" />
                    <AlertDescription className="text-blue-400">
                      وضعیت: {trainingStatus.status} - زمان تخمینی: {trainingStatus.estimated_time}
                    </AlertDescription>
                  </Alert>
                )}

                <Button 
                  onClick={startTraining}
                  disabled={isLoading || !recommendation}
                  className="bg-green-600 hover:bg-green-700 text-white"
                >
                  {isLoading ? 'در حال شروع...' : 'شروع آموزش مدل'}
                </Button>

                {!recommendation && (
                  <Alert className="bg-yellow-900/20 border-yellow-600">
                    <AlertCircle className="h-4 w-4" />
                    <AlertDescription className="text-yellow-400">
                      ابتدا باید پیشنهاد مدل را دریافت کنید
                    </AlertDescription>
                  </Alert>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          {/* History Tab */}
          <TabsContent value="history">
            <Card className="bg-slate-800/50 backdrop-blur border-slate-700">
              <CardHeader>
                <CardTitle className="text-white flex items-center gap-2">
                  <BarChart3 className="h-5 w-5 text-purple-400" />
                  تاریخچه پیشنهادات
                </CardTitle>
              </CardHeader>
              <CardContent>
                {recentRecommendations.length > 0 ? (
                  <div className="space-y-4">
                    {recentRecommendations.map((rec, index) => (
                      <div key={index} className="bg-slate-900/50 p-4 rounded-lg border border-slate-700">
                        <div className="flex justify-between items-start mb-2">
                          <div>
                            <Badge className="bg-purple-600 text-white">
                              {rec.request?.model_type || 'Unknown'}
                            </Badge>
                            <Badge variant="outline" className="ml-2 border-slate-600 text-gray-400">
                              {rec.request?.market_type || 'Unknown'}
                            </Badge>
                          </div>
                          <span className="text-xs text-gray-500">
                            {new Date(rec.timestamp).toLocaleDateString('fa-IR')}
                          </span>
                        </div>
                        <p className="text-gray-400 text-sm truncate">
                          {typeof rec.recommendation === 'string' 
                            ? rec.recommendation.substring(0, 100) + '...'
                            : JSON.stringify(rec.recommendation).substring(0, 100) + '...'
                          }
                        </p>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="text-center py-12 text-gray-400">
                    <BarChart3 className="h-16 w-16 mx-auto mb-4 opacity-50" />
                    <p>هنوز پیشنهادی ثبت نشده است</p>
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}

export default App;