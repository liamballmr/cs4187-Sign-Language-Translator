#include "ofApp.h"

void ofApp::setup() {
	ofSetWindowTitle("Sign Language Translator (ANBC + HMM)");
	ofSetFrameRate(30);

	// 1. 初始化 Webcam（640x480 運算速度快且夠用）
	cam.setup(640, 480);

	// 2. 設定固定 ROI 引導框（畫面右側，物理隔絕臉部）
	roiRect = cv::Rect(320, 80, 260, 260);

	// 3. 初始化 GUI 滑桿（預設為常見室內環境的 YCrCb 膚色經驗值）
	gui.setup("YCrCb Segmentation");
	gui.add(crMin.set("Cr Min", 133, 0, 255));
	gui.add(crMax.set("Cr Max", 173, 0, 255));
	gui.add(cbMin.set("Cb Min", 77, 0, 255));
	gui.add(cbMax.set("Cb Max", 127, 0, 255));
	gui.add(morphSize.set("Morph Kernel", 5, 3, 15));
	gui.add(minArea.set("Min Contour Area", 4000, 500, 30000));
	gui.setPosition(10, 10);

	// 4. 初始化 HOG：winSize=64x64, block=16x16, stride=8x8, cell=8x8, nbins=9 -> 固定 1764 維
	hog = cv::HOGDescriptor(
		cv::Size(64, 64),
		cv::Size(16, 16),
		cv::Size(8, 8),
		cv::Size(8, 8),
		9);

	// 5. 初始化靜態資料集維度
	staticData.setNumDimensions(NUM_FEATURES);
	staticData.setDatasetName("ASL_Static_Features");

	// 設定 ANBC 參數（先關閉 NullRejection 確保輸出機率）
	anbc.enableNullRejection(false);
	anbc.setNullRejectionCoeff(5.0); // 容忍範圍（越大越寬鬆）

	// 若本地已有存檔，啟動時自動載入
	if (staticData.load(ofToDataPath("static_samples.grt"))) {
		statusMsg = "Loaded samples: " + ofToString(staticData.getNumSamples());
	}
	if (anbc.load(ofToDataPath("static_model.grt"))) {
		isModelTrained = true;
		statusMsg += " | Model loaded!";
	}

	// 6. 初始化動態時間序列資料集（每幀輸入 2 維速度向量：dx, dy）
	dynamicData.setNumDimensions(2);
	dynamicData.setDatasetName("ASL_Dynamic_Trajectories");

	// 設定 HMM 參數（預設即為 HMM_CONTINUOUS + HMM_LEFTRIGHT + delta=1）
	hmm.setDownsampleFactor(1); // 軌跡約 8~30 幀，設 1 不降採樣
	hmm.setCommitteeSize(3); // 投票數（若樣本數足夠可調至 5）
	hmm.setAutoEstimateSigma(true); // 自動估計高斯距離寬度 sigma
	hmm.enableScaling(true);

	// 自動載入先前存好的動態資料與模型
	if (dynamicData.load(ofToDataPath("dynamic_samples.grt"))) {
		statusMsg += " | DynSamples: " + ofToString(dynamicData.getNumSamples());
	}
	if (hmm.load(ofToDataPath("dynamic_model.grt"))) {
		isDynamicTrained = true;
		statusMsg += " | HMM loaded!";
	}
}

void ofApp::update() {
	cam.update();
	if (!cam.isFrameNew()) return;

	// 1. 轉成 OpenCV 的 cv::Mat 並水平鏡像（照鏡子操作較直覺）
	cv::Mat frameRgb = ofxCv::toCv(cam.getPixels());
	cv::Mat frameBgr;
	cv::cvtColor(frameRgb, frameBgr, cv::COLOR_RGB2BGR);
	cv::flip(frameBgr, frameBgr, 1);

	// 2. 執行手掌分割
	hasHand = segmentHand(frameBgr);

	if (hasHand && !bestContour.empty()) {
		currentFeatures = extractStaticFeatures(bestContour);
		if (!handGrayResized.empty()) {
			ofxCv::toOf(handGrayResized, handGrayImg);
			handGrayImg.update();
		}

		// 即時推論 + 貝葉斯平滑 + 輸出狀態機（錄製或追蹤動態軌跡時暫停）
		if (!isRecordingDynamic && !isTrackingLiveDynamic && !hasNaN && currentFeatures.size() == NUM_FEATURES && isModelTrained) {
			GRT::VectorFloat sample(static_cast<UINT>(currentFeatures.size()));
			for (size_t i = 0; i < currentFeatures.size(); ++i) {
				sample[static_cast<UINT>(i)] = currentFeatures[i];
			}
			if (anbc.predict(sample)) {
				GRT::VectorDouble likelihoods = anbc.getClassLikelihoods();
				updateBayesianFilter(likelihoods);

				if (!posterior.empty()) {
					// 找出平滑後機率最高的類別
					auto maxIt = std::max_element(posterior.begin(), posterior.end());
					int bestIdx = static_cast<int>(std::distance(posterior.begin(), maxIt));
					UINT predictedLabel = anbc.getClassLabels()[bestIdx];
					updateOutputFSM(static_cast<int>(predictedLabel), *maxIt);
				}
			}
		}
	} else {
		currentFeatures.clear();
		// 手離開 ROI 時解除鎖定
		outState = OutputState::STATE_IDLE;
	}

	// 3. 將 cleanMask 轉回 ofImage 供畫面右側預覽
	if (!cleanMask.empty()) {
		ofxCv::toOf(cleanMask, maskImg);
		maskImg.update();
	}

	// 4. 計算質心速度向量 (dx, dy) 與動態軌跡處理
	float now = ofGetElapsedTimef();
	if (hasHand) {
		if (hasPrevCentroid) {
			float dx = currentCentroid.x - prevCentroid.x;
			float dy = currentCentroid.y - prevCentroid.y;
			float speed = std::sqrt(dx * dx + dy * dy);

			if (isRecordingDynamic) {
				// 【手動錄製模式】按 D 錄製訓練樣本
				// 過濾極小手震（幅值 > 1.5 像素才視為有效移動）
				if (speed > 1.5f) {
					GRT::VectorFloat v(2);
					v[0] = dx / speed; // 單位化方向，讓快慢不同的比劃都能匹配
					v[1] = dy / speed;
					trajectoryBuffer.push_back(v);
					drawTrajectory.push_back(ofPoint(currentCentroid.x, currentCentroid.y));
				}
			} else if (isDynamicTrained && (now - lastDynamicPredTime >= dynamicCooldown)) {
				// 【即時自動預測模式】
				if (!isTrackingLiveDynamic && speed > startSpeedThresh) {
					// 偵測到明顯移動 -> 開始收集即時軌跡
					isTrackingLiveDynamic = true;
					liveTrajectory.clear();
					drawLiveTrajectory.clear();
					lastMoveTime = now;
				}

				if (isTrackingLiveDynamic) {
					if (speed > stopSpeedThresh) {
						GRT::VectorFloat v(2);
						v[0] = dx / speed;
						v[1] = dy / speed;
						liveTrajectory.push_back(v);
						drawLiveTrajectory.push_back(ofPoint(currentCentroid.x, currentCentroid.y));
						lastMoveTime = now;
					} else if (now - lastMoveTime >= dynamicIdleTimeout) {
						// 靜止超過 timeout -> 檢查幀數與總移動距離後觸發 HMM 即時預測
						if (liveTrajectory.getNumRows() >= 10) {
							// 計算 drawLiveTrajectory 的總軌跡長度
							float totalDist = 0.0f;
							for (size_t i = 1; i < drawLiveTrajectory.size(); ++i) {
								totalDist += drawLiveTrajectory[i].distance(drawLiveTrajectory[i - 1]);
							}

							if (totalDist >= minDynamicPathLen) { // 必須有明顯大動作才預測
								if (hmm.predict(liveTrajectory)) {
									UINT predLabel = hmm.getPredictedClassLabel();
									double maxLikelihood = hmm.getMaximumLikelihood();
									if (predLabel > 0 && predLabel < dynamicLabelNames.size()) {
										outputText += dynamicLabelNames[predLabel];
										statusMsg = "Live HMM: " + dynamicLabelNames[predLabel] + " (Lik: " + ofToString(maxLikelihood, 2) + ")";
										lastDynamicPredTime = now;
									}
								}
							} else {
								statusMsg = "Motion too small (ignored): " + ofToString(totalDist, 0) + "px";
							}
						}

						// 重置狀態，準備下一次手勢
						isTrackingLiveDynamic = false;
						liveTrajectory.clear();
						drawLiveTrajectory.clear();
					}
				}
			}
		}
		prevCentroid = currentCentroid;
		hasPrevCentroid = true;
	} else {
		hasPrevCentroid = false;
		isTrackingLiveDynamic = false;
		liveTrajectory.clear();
		drawLiveTrajectory.clear();
	}
}

bool ofApp::segmentHand(const cv::Mat & frameBgr) {
	// 防呆：確保 ROI 不超出攝影機畫面
	cv::Rect safeRoi = roiRect & cv::Rect(0, 0, frameBgr.cols, frameBgr.rows);
	cv::Mat roiBgr = frameBgr(safeRoi);

	// 保留灰階 ROI（供里程碑 2 的 HOG 使用）
	cv::cvtColor(roiBgr, grayRoi, cv::COLOR_BGR2GRAY);

	// Step 1: 轉至 YCrCb 並依 Cr/Cb 範圍過濾膚色（Y 放寬為 0~255）
	cv::Mat roiYCrCb;
	cv::cvtColor(roiBgr, roiYCrCb, cv::COLOR_BGR2YCrCb);

	cv::Mat mask;
	cv::inRange(
		roiYCrCb,
		cv::Scalar(0, crMin.get(), cbMin.get()),
		cv::Scalar(255, crMax.get(), cbMax.get()),
		mask);

	// Step 2: 形態學去噪（必須先 Opening 去雜點，再 Closing 補破洞）
	int k = (morphSize.get() % 2 == 0) ? morphSize.get() + 1 : morphSize.get();
	cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
	cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
	cv::morphologyEx(mask, cleanMask, cv::MORPH_CLOSE, kernel);

	// Step 3: 尋找所有外輪廓，選出面積最大且超過閾值者
	std::vector<std::vector<cv::Point>> contours;
	cv::findContours(cleanMask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

	double maxArea = static_cast<double>(minArea.get());
	int bestIdx = -1;
	for (int i = 0; i < static_cast<int>(contours.size()); ++i) {
		double area = cv::contourArea(contours[i]);
		if (area > maxArea) {
			maxArea = area;
			bestIdx = i;
		}
	}

	bestContour.clear();
	if (bestIdx == -1) return false;

	bestContour = contours[bestIdx];

	// Step 4: 計算質心 (c_x, c_y)（供里程碑 4 動態軌跡使用）
	cv::Moments m = cv::moments(bestContour);
	if (m.m00 > 0.0) {
		currentCentroid.x = static_cast<float>(m.m10 / m.m00);
		currentCentroid.y = static_cast<float>(m.m01 / m.m00);
	}
	return true;
}

std::vector<float> ofApp::extractStaticFeatures(const std::vector<cv::Point> & contour) {
	std::vector<float> features;
	if (contour.empty() || grayRoi.empty()) return features;

	// -----------------------------------------
	// 1. Hu 不變矩（7 維：平移、縮放、旋轉不變）
	// -----------------------------------------
	cv::Moments m = cv::moments(contour);
	double hu[7] = { 0.0 };
	cv::HuMoments(m, hu);

	for (int i = 0; i < 7; ++i) {
		double val = hu[i];
		// 防呆：避免 log10(0) 產生 -Inf
		if (std::abs(val) < 1e-12) {
			features.push_back(0.0f);
		} else {
			double sign = (val >= 0.0) ? 1.0 : -1.0;
			features.push_back(static_cast<float>(-sign * std::log10(std::abs(val))));
		}
	}

	// -----------------------------------------
	// 2. 幾何比例特徵（2 維：Solidity + 長寬比）
	// -----------------------------------------
	double contourArea = cv::contourArea(contour);
	std::vector<cv::Point> hull;
	cv::convexHull(contour, hull);
	double hullArea = cv::contourArea(hull);

	currentSolidity = (hullArea > 1e-6)
		? static_cast<float>(contourArea / hullArea)
		: 0.0f;
	features.push_back(currentSolidity);

	// 使用軸對齊外接矩形（刻意保留 U vs H 等直立/橫放方向差異）
	cv::Rect bbox = cv::boundingRect(contour);
	currentAspectRatio = (bbox.height > 0)
		? static_cast<float>(bbox.width) / static_cast<float>(bbox.height)
		: 0.0f;
	features.push_back(currentAspectRatio);

	// -----------------------------------------
	// 3. HOG 方向梯度直方圖（1764 維：捕捉握拳折線）
	// -----------------------------------------
	cv::Rect safeBox = bbox & cv::Rect(0, 0, grayRoi.cols, grayRoi.rows);
	if (safeBox.width > 0 && safeBox.height > 0) {
		cv::Mat handGrayCrop = grayRoi(safeBox);
		cv::resize(handGrayCrop, handGrayResized, cv::Size(64, 64));

		std::vector<float> hogDescriptors;
		hog.compute(handGrayResized, hogDescriptors);
		features.insert(features.end(), hogDescriptors.begin(), hogDescriptors.end());
	}

	// -----------------------------------------
	// 4. 數值安全檢查（確認無 NaN 或 Inf）
	// -----------------------------------------
	hasNaN = false;
	for (float f : features) {
		if (!std::isfinite(f)) {
			hasNaN = true;
			break;
		}
	}

	return features;
}

void ofApp::draw() {
	ofBackground(30);

	// 1. 畫出鏡像後的攝影機畫面（放在 x=240 避開左側 GUI）
	ofPushMatrix();
	ofTranslate(240 + 640, 20);
	ofScale(-1, 1);
	cam.draw(0, 0);
	ofPopMatrix();

	// 2. 畫出固定 ROI 引導框
	ofNoFill();
	ofSetColor(hasHand ? ofColor::limeGreen : ofColor::yellow);
	ofSetLineWidth(2);
	ofDrawRectangle(240 + roiRect.x, 20 + roiRect.y, roiRect.width, roiRect.height);

	// 3. 在右側顯示去噪後的二值化遮罩 M_clean
	ofSetColor(255);
	if (maskImg.isAllocated()) {
		maskImg.draw(900, 20, 260, 260);
	}
	ofDrawBitmapString("Clean Mask (M_clean)", 900, 300);

	// 4. 在遮罩上疊畫最大輪廓與質心
	if (hasHand && !bestContour.empty()) {
		ofNoFill();
		ofSetColor(ofColor::cyan);
		ofBeginShape();
		for (const auto & pt : bestContour) {
			ofVertex(900 + pt.x, 20 + pt.y);
		}
		ofEndShape(true);

		ofFill();
		ofSetColor(ofColor::red);
		ofDrawCircle(900 + currentCentroid.x, 20 + currentCentroid.y, 5);
	}

	// 5. 畫出正在錄製或剛錄完的動態質心軌跡線（橘紅）與即時追蹤軌跡線（黃色）
	if (drawTrajectory.size() > 1) {
		ofNoFill();
		ofSetColor(ofColor::orangeRed);
		ofSetLineWidth(3);
		ofBeginShape();
		for (const auto & pt : drawTrajectory) {
			ofVertex(900 + pt.x, 20 + pt.y);
		}
		ofEndShape(false);
		ofSetLineWidth(1);
	}
	if (drawLiveTrajectory.size() > 1) {
		ofNoFill();
		ofSetColor(ofColor::yellow);
		ofSetLineWidth(2);
		ofBeginShape();
		for (const auto & pt : drawLiveTrajectory) {
			ofVertex(900 + pt.x, 20 + pt.y);
		}
		ofEndShape(false);
		ofSetLineWidth(1);
	}

	// 6. 狀態文字與 HOG 預覽（放大到 128x128 方便觀察陰影與折線）
	ofSetColor(255);
	ofDrawBitmapString(hasHand ? "Status: HAND DETECTED" : "Status: NO HAND", 900, 325);

	if (hasHand && handGrayImg.isAllocated()) {
		ofSetColor(255);
		handGrayImg.draw(900, 360, 128, 128);
		ofDrawBitmapString("HOG Input (64x64 Gray)", 900, 505);

		std::string info = "Feature Dim: " + ofToString(currentFeatures.size()) + "\n" + "Solidity: " + ofToString(currentSolidity, 3) + "\n" + "AspectRatio: " + ofToString(currentAspectRatio, 3) + "\n" + "Valid (No NaN/Inf): " + (hasNaN ? "ERROR" : "OK");
		ofDrawBitmapString(info, 900, 530);
	}

	// 7. 顯示狀態與翻譯結果（放在畫面下方）
	ofSetColor(255, 220, 100);
	ofDrawBitmapString("Msg: " + statusMsg, 240, 520);
	ofDrawBitmapString("Static: [1-6] Label | [R] Rec | [T] Train | [Space] | [C] Clear", 240, 540);
	ofDrawBitmapString("Dynamic: [7/8] J/Z | [D] Rec/Stop | [H] Train HMM | [P] Predict", 240, 558);

	ofSetColor(100, 255, 150);
	std::string stateStr = (outState == OutputState::STATE_IDLE) ? "IDLE" : (outState == OutputState::STATE_TIMING) ? "TIMING..."
																													: "LOCKED";
	ofDrawBitmapString("FSM State: " + stateStr, 240, 582);

	ofSetColor(255);
	ofDrawBitmapString("Output Text: " + outputText, 240, 610);

	// 除錯用：確認模型與後驗機率陣列是否正常更新
	ofSetColor(200);
	ofDrawBitmapString("Trained: " + ofToString(isModelTrained) + " | Posterior Size: " + ofToString(posterior.size()) + " | HMM: " + ofToString(isDynamicTrained), 240, 635);

	// 8. 繪製平滑後的各類別機率長條（移到下方空白區，避免蓋住 Clean Mask）
	if (isModelTrained && !posterior.empty()) {
		auto labels = anbc.getClassLabels();
		ofFill(); // 確保是實心填滿，避免被步驟 2 的 ofNoFill() 影響
		for (size_t k = 0; k < posterior.size(); ++k) {
			int y = 665 + static_cast<int>(k) * 28;
			std::string name = (labels[k] < labelNames.size()) ? labelNames[labels[k]] : ofToString(labels[k]);

			ofSetColor(255);
			ofDrawBitmapString(name + ": " + ofToString(posterior[k], 2), 240, y);

			ofSetColor(80, 200, 120);
			ofDrawRectangle(310, y - 12, static_cast<float>(posterior[k]) * 180.0f, 16);
		}
	}

	gui.draw();
}

void ofApp::trainStaticModel() {
	if (staticData.getNumSamples() < 5 || staticData.getNumClasses() < 2) {
		statusMsg = "Need at least 2 classes and 5+ samples to train!";
		return;
	}

	// 毫秒級本地重新計算所有類別的均值 mu 與變異數 sigma^2
	if (anbc.train(staticData)) {
		isModelTrained = true;
		posterior.clear(); // 重置先驗機率
		statusMsg = "Trained OK! Classes: " + ofToString(staticData.getNumClasses()) + " | Samples: " + ofToString(staticData.getNumSamples());

		// 雙檔分離存檔：同時儲存原始樣本集與模型快照
		staticData.save(ofToDataPath("static_samples.grt"));
		anbc.save(ofToDataPath("static_model.grt"));
	} else {
		statusMsg = "Training failed!";
	}
}

void ofApp::trainDynamicModel() {
	if (dynamicData.getNumSamples() < 4 || dynamicData.getNumClasses() < 2) {
		statusMsg = "Dynamic: Need 2+ classes (J, Z) and 4+ trajectories!";
		return;
	}

	if (hmm.train(dynamicData)) {
		isDynamicTrained = true;
		statusMsg = "HMM Trained OK! Classes: " + ofToString(dynamicData.getNumClasses()) + " | Samples: " + ofToString(dynamicData.getNumSamples());

		// 雙軌獨立存檔，不會覆蓋靜態 static_model.grt
		dynamicData.save(ofToDataPath("dynamic_samples.grt"));
		hmm.save(ofToDataPath("dynamic_model.grt"));
	} else {
		statusMsg = "HMM Training failed!";
	}
}

void ofApp::updateBayesianFilter(const GRT::VectorDouble & classLikelihoods) {
	const size_t K = classLikelihoods.size();
	if (K == 0) return;

	if (posterior.size() != K) {
		posterior.assign(K, 1.0 / static_cast<double>(K));
	}

	// 遞迴貝葉斯更新（加上遺忘常數 epsilon 防機率鎖死）
	std::vector<double> nextPosterior(K, 0.0);
	double sum = 0.0;
	for (size_t k = 0; k < K; ++k) {
		double likelihood = std::max(classLikelihoods[k], 1e-12);
		nextPosterior[k] = likelihood * (posterior[k] + epsilon);
		sum += nextPosterior[k];
	}

	// 歸一化防呆
	if (sum > 0.0) {
		for (size_t k = 0; k < K; ++k) {
			posterior[k] = nextPosterior[k] / sum;
		}
	}
}

void ofApp::updateOutputFSM(int bestLabel, double bestProb) {
	float now = ofGetElapsedTimef(); // 使用真實時間秒數，避免掉幀影響

	switch (outState) {
	case OutputState::STATE_IDLE:
		if (bestProb >= highThresh && bestLabel > 0) {
			candidateLabel = bestLabel;
			stateStartTime = now;
			outState = OutputState::STATE_TIMING;
		}
		break;

	case OutputState::STATE_TIMING:
		// 若候選字改變或跌破 High Level，重置計時器
		if (bestLabel != candidateLabel || bestProb < highThresh) {
			outState = OutputState::STATE_IDLE;
			candidateLabel = -1;
		} else if (now - stateStartTime >= dwellSeconds) {
			// 連續穩定達 0.8 秒，寫入緩衝區並進入鎖定狀態
			if (candidateLabel >= 0 && candidateLabel < static_cast<int>(labelNames.size())) {
				outputText += labelNames[candidateLabel];
			}
			outState = OutputState::STATE_LOCKED;
		}
		break;

	case OutputState::STATE_LOCKED:
		// 停留在 Hysteresis 區間內維持鎖定，跌破 Low Level 才解鎖
		if (bestProb < lowThresh) {
			outState = OutputState::STATE_IDLE;
			candidateLabel = -1;
		}
		break;
	}
}

void ofApp::keyPressed(int key) {
	// 按數字 1~6 切換目前要錄製的手語類別（對應 A, B, C, L, O, V）
	if (key >= '1' && key <= '6') {
		currentRecordLabel = key - '0';
		statusMsg = "Selected Label: " + labelNames[currentRecordLabel];
	}
	// 按 7 選動態 'J'，按 8 選動態 'Z'
	else if (key == '7') {
		currentDynamicLabel = 1;
		statusMsg = "Dynamic Label: J";
	} else if (key == '8') {
		currentDynamicLabel = 2;
		statusMsg = "Dynamic Label: Z";
	}
	// 按 'd' 切換「開始 / 結束」錄製一段動態軌跡
	else if (key == 'd' || key == 'D') {
		if (!isRecordingDynamic) {
			// 開始錄製：清空緩衝區
			trajectoryBuffer.clear();
			drawTrajectory.clear();
			isRecordingDynamic = true;
			statusMsg = "Recording Dynamic [" + dynamicLabelNames[currentDynamicLabel] + "]... Press 'D' to stop.";
		} else {
			// 結束錄製：至少要有 8 幀有效移動才存成一筆樣本
			isRecordingDynamic = false;
			if (trajectoryBuffer.getNumRows() >= 8) {
				dynamicData.addSample(currentDynamicLabel, trajectoryBuffer);
				statusMsg = "Saved Trajectory [" + dynamicLabelNames[currentDynamicLabel] + "] Frames: " + ofToString(trajectoryBuffer.getNumRows()) + " | Total: " + ofToString(dynamicData.getNumSamples());
			} else {
				statusMsg = "Trajectory too short (need 8+ moving frames)!";
			}
		}
	}
	// 按 'h' 訓練 HMM 動態模型並存檔
	else if (key == 'h' || key == 'H') {
		trainDynamicModel();
	}
	// 按 'p' 用剛錄完的軌跡直接做一次 HMM 預測驗證
	else if (key == 'p' || key == 'P') {
		if (isDynamicTrained && trajectoryBuffer.getNumRows() >= 8) {
			if (hmm.predict(trajectoryBuffer)) {
				UINT predLabel = hmm.getPredictedClassLabel();
				if (predLabel < dynamicLabelNames.size()) {
					outputText += dynamicLabelNames[predLabel];
					statusMsg = "HMM Predicted: " + dynamicLabelNames[predLabel];
				}
			} else {
				statusMsg = "HMM predict failed!";
			}
		} else {
			statusMsg = "Need trained HMM and valid trajectory first!";
		}
	}
	// 按 'r' 錄製單筆當前特徵向量
	else if (key == 'r' || key == 'R') {
		if (hasHand && !hasNaN && currentFeatures.size() == NUM_FEATURES) {
			GRT::VectorFloat sample(static_cast<UINT>(currentFeatures.size()));
			for (size_t i = 0; i < currentFeatures.size(); ++i) {
				sample[static_cast<UINT>(i)] = currentFeatures[i];
			}
			staticData.addSample(currentRecordLabel, sample);
			statusMsg = "Recorded [" + labelNames[currentRecordLabel] + "] Total: " + ofToString(staticData.getNumSamples());
		} else {
			statusMsg = "Cannot record: No valid hand detected!";
		}
	}
	// 按 't' 立即訓練並雙檔儲存
	else if (key == 't' || key == 'T') {
		trainStaticModel();
	}
	// 退格與清空翻譯文字
	else if (key == OF_KEY_BACKSPACE && !outputText.empty()) {
		outputText.pop_back();
	} else if (key == 'c' || key == 'C') {
		outputText.clear();
	} else if (key == ' ') {
		outputText += " ";
	}
}
