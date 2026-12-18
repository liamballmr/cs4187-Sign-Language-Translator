#pragma once
#include "ofMain.h"
#include "ofxCv.h"
#include "ofxGrt.h" 
#include "ofxGui.h"

enum class OutputState { STATE_IDLE,
	STATE_TIMING,
	STATE_LOCKED };

class ofApp : public ofBaseApp {
public:
	void setup() override;
	void update() override;
	void draw() override;
	void keyPressed(int key) override; // 新增：鍵盤控制錄製、訓練與存讀檔

private:
	ofVideoGrabber cam;
	cv::Rect roiRect;
	cv::Mat grayRoi, cleanMask, handGrayResized;
	ofImage maskImg, handGrayImg;
	std::vector<cv::Point> bestContour;
	cv::Point2f currentCentroid { 0.0f, 0.0f };
	bool hasHand = false;

	ofxPanel gui;
	ofParameter<int> crMin, crMax, cbMin, cbMax, minArea, morphSize;

	cv::HOGDescriptor hog;
	std::vector<float> currentFeatures;
	float currentSolidity = 0.0f;
	float currentAspectRatio = 0.0f;
	bool hasNaN = false;

	bool segmentHand(const cv::Mat & frameBgr);
	std::vector<float> extractStaticFeatures(const std::vector<cv::Point> & contour);

	// ofxGrt 靜態分類與防抖輸出
	static constexpr UINT NUM_FEATURES = 1773; // 7 Hu + 2 Geom + 1764 HOG

	GRT::ClassificationData staticData;
	GRT::ANBC anbc;
	bool isModelTrained = false;

	// 類別對照表（Label 0 保留給 GRT 的 Null，實際類別從 1 開始）
	std::vector<std::string> labelNames = { "Null", "A", "B", "C", "L", "O", "V" };
	UINT currentRecordLabel = 1; // 預設錄製 'A'

	// 時間貝葉斯平滑
	std::vector<double> posterior;
	double epsilon = 0.01; // 遺忘常數，防機率鎖死

	// 雙門檻遲滯與停留確認狀態機
	float highThresh = 0.70f;
	float lowThresh = 0.35f;
	float dwellSeconds = 0.80f;
	float stateStartTime = 0.0f;
	int candidateLabel = -1;
	OutputState outState = OutputState::STATE_IDLE;

	std::string outputText; // 翻譯緩衝區
	std::string statusMsg = "Ready: Press 1-6 to select label, 'r' to record, 't' to train";

	void trainStaticModel();
	void updateBayesianFilter(const GRT::VectorDouble & classLikelihoods);
	void updateOutputFSM(int bestLabel, double bestProb);

	//動態手勢 (HMM) 與質心軌跡 ---
	GRT::TimeSeriesClassificationData dynamicData;
	GRT::HMM hmm;
	bool isDynamicTrained = false;

	// 動態類別對照表（Label 1 = J, Label 2 = Z）
	std::vector<std::string> dynamicLabelNames = { "Null", "J", "Z" };
	UINT currentDynamicLabel = 1; // 預設錄製 'J'

	// 質心速度與軌跡緩衝區
	cv::Point2f prevCentroid { 0.0f, 0.0f };
	bool hasPrevCentroid = false;
	bool isRecordingDynamic = false;
	GRT::MatrixFloat trajectoryBuffer;
	std::vector<ofPoint> drawTrajectory; // 僅用於畫面畫出移動軌跡線

	void trainDynamicModel();

	bool isTrackingLiveDynamic = false;
	float lastMoveTime = 0.0f;
	float startSpeedThresh = 8.0f; // 啟動動態追蹤的速度閾值（px/frame）
	float stopSpeedThresh = 3.0f; // 判定靜止的速度閾值
	float dynamicIdleTimeout = 0.4f; // 靜止多久後自動送進 HMM 預測（秒）
	float dynamicCooldown = 0.6f; // 預測完成後的冷卻時間（秒）
	float lastDynamicPredTime = 0.0f;

	GRT::MatrixFloat liveTrajectory;
	std::vector<ofPoint> drawLiveTrajectory;

	float minDynamicPathLen = 80.0f; // 最小總移動距離（避免原地抖動誤觸）
};
