// =====================================================
// Brain Tumor Detection System - Main Script
// =====================================================

document.addEventListener('DOMContentLoaded', () => {

    console.log('AI Brain Tumor Detection System Initialized');

    initializeSmoothScrolling();
    highlightActiveNavigation();

});

// =====================================================
// Smooth Scroll Navigation
// =====================================================

function initializeSmoothScrolling() {

    const navigationLinks = document.querySelectorAll('a[href^="#"]');

    navigationLinks.forEach(link => {

        link.addEventListener('click', event => {

            event.preventDefault();

            const section = document.querySelector(
                link.getAttribute('href')
            );

            if (section) {

                section.scrollIntoView({
                    behavior: 'smooth'
                });

            }

        });

    });

}

// =====================================================
// Active Navigation Highlight
// =====================================================

function highlightActiveNavigation() {

    const currentPage = window.location.pathname;

    const navItems = document.querySelectorAll('.nav-link');

    navItems.forEach(item => {

        if (item.getAttribute('href') === currentPage) {

            item.classList.add('active');

        }

    });

}

// =====================================================
// Prediction Page Elements
// =====================================================

const uploadInput = document.getElementById('imageUpload');

if (uploadInput) {

    const uploadBox = document.getElementById('uploadArea');

    const previewContainer = document.getElementById('imagePreview');

    const analyzeButton = document.getElementById('predictBtn');

    const predictionContainer = document.getElementById('resultSection');

    const loadingSpinner = document.getElementById('spinnerContainer');

    // -------------------------------------------------
    // Drag & Drop Events
    // -------------------------------------------------

    [
        'dragenter',
        'dragover',
        'dragleave',
        'drop'
    ].forEach(eventType => {

        uploadBox.addEventListener(
            eventType,
            stopBrowserDefaults,
            false
        );

    });

    function stopBrowserDefaults(event) {

        event.preventDefault();
        event.stopPropagation();

    }

    // -------------------------------------------------
    // Upload Area Hover Effect
    // -------------------------------------------------

    ['dragenter', 'dragover'].forEach(eventType => {

        uploadBox.addEventListener(eventType, () => {

            uploadBox.classList.add('dragover');

        });

    });

    ['dragleave', 'drop'].forEach(eventType => {

        uploadBox.addEventListener(eventType, () => {

            uploadBox.classList.remove('dragover');

        });

    });

    // -------------------------------------------------
    // Drop File
    // -------------------------------------------------

    uploadBox.addEventListener('drop', event => {

        const droppedFiles = event.dataTransfer.files;

        uploadInput.files = droppedFiles;

        processUploadedFiles(droppedFiles);

    });

    // -------------------------------------------------
    // File Input Change
    // -------------------------------------------------

    uploadInput.addEventListener('change', function () {

        processUploadedFiles(this.files);

    });

    // -------------------------------------------------
    // Validate Uploaded Files
    // -------------------------------------------------

    function processUploadedFiles(files) {

        if (files.length === 0) return;

        const selectedFile = files[0];

        if (!selectedFile.type.startsWith('image/')) {

            alert('Please upload a valid image file.');

            return;

        }

        displayImagePreview(selectedFile);

        analyzeButton.disabled = false;

    }

    // -------------------------------------------------
    // Image Preview
    // -------------------------------------------------

    function displayImagePreview(file) {

        const reader = new FileReader();

        reader.onload = event => {

            previewContainer.innerHTML = `
                <img 
                    src="${event.target.result}"
                    class="preview-image"
                    alt="MRI Preview"
                >
            `;

        };

        reader.readAsDataURL(file);

    }

    // -------------------------------------------------
    // Analyze Button
    // -------------------------------------------------

    if (analyzeButton) {

        analyzeButton.addEventListener(
            'click',
            startPredictionProcess
        );

    }

    // =================================================
    // Prediction Request
    // =================================================

    async function startPredictionProcess() {

        const imageFile = uploadInput.files[0];

        const selectedModel = document.getElementById(
            'modelSelect'
        ).value;

        if (!imageFile) {

            alert('Please upload an MRI image first.');

            return;

        }

        const formData = new FormData();

        formData.append('file', imageFile);

        formData.append('model', selectedModel);

        // Show Loading
        loadingSpinner.style.display = 'block';

        predictionContainer.style.display = 'none';

        analyzeButton.disabled = true;

        try {

            const response = await fetch('/api/predict', {

                method: 'POST',
                body: formData

            });

            const predictionResult = await response.json();

            if (!response.ok) {

                throw new Error(
                    predictionResult.error ||
                    'Prediction failed'
                );

            }

            showPredictionResult(predictionResult);

        } catch (predictionError) {

            console.error(
                'Prediction Error:',
                predictionError
            );

            alert(
                'Unable to analyze image. Please try again.'
            );

        } finally {

            loadingSpinner.style.display = 'none';

            analyzeButton.disabled = false;

        }

    }

    // =================================================
    // Display Prediction Result
    // =================================================

    function showPredictionResult(resultData) {

        const tumorDetected = resultData.tumor_detected;

        const resultColor = (
            tumorDetected
                ? 'bg-danger'
                : 'bg-success'
        );

        const resultIcon = (
            tumorDetected
                ? 'fa-exclamation-circle'
                : 'fa-check-circle'
        );

        predictionContainer.innerHTML = `

            <div class="result-card animate-in">

                <div class="text-center mb-4">

                    <span class="result-badge badge ${resultColor}">

                        <i class="fas ${resultIcon} me-2"></i>

                        ${resultData.prediction}

                    </span>

                </div>

                <div class="row mb-4">

                    <div class="col-md-6">

                        <h5>
                            <i class="fas fa-robot me-2"></i>
                            AI Model
                        </h5>

                        <p class="text-muted">
                            ${resultData.model_used}
                        </p>

                    </div>

                    <div class="col-md-6">

                        <h5>
                            <i class="fas fa-clock me-2"></i>
                            Scan Time
                        </h5>

                        <p class="text-muted">
                            ${resultData.generated_at}
                        </p>

                    </div>

                </div>

                <div class="mb-4">

                    <h5>
                        <i class="fas fa-chart-line me-2"></i>
                        Confidence Score
                    </h5>

                    <div class="confidence-bar">

                        <div 
                            class="confidence-fill"
                            style="width: ${resultData.confidence}%"
                        >

                            ${resultData.confidence.toFixed(2)}%

                        </div>

                    </div>

                </div>

                ${resultData.visualization ? `

                    <div class="mt-4">

                        <h5>
                            <i class="fas fa-image me-2"></i>
                            Result Visualization
                        </h5>

                        <img
                            src="data:image/png;base64,${resultData.visualization}"
                            class="img-fluid rounded"
                            alt="Prediction Visualization"
                        >

                    </div>

                ` : ''}

                <div class="text-center mt-4">

                    <button
                        class="btn btn-primary"
                        onclick="window.location.reload()"
                    >

                        <i class="fas fa-redo me-2"></i>

                        Analyze Another MRI

                    </button>

                </div>

            </div>
        `;

        predictionContainer.style.display = 'block';

        predictionContainer.scrollIntoView({
            behavior: 'smooth'
        });

    }

}

// =====================================================
// Visualization Dashboard
// =====================================================

if (document.getElementById('accuracyChart')) {

    fetchComparisonData();

}

// =====================================================
// Load Comparison Dataset
// =====================================================

async function fetchComparisonData() {

    try {

        const response = await fetch('/api/comparison');

        const comparisonData = await response.json();

        if (comparisonData.error) {

            console.error(
                'Comparison dataset unavailable'
            );

            return;

        }

        generateCharts(comparisonData);

    } catch (dashboardError) {

        console.error(
            'Chart Loading Error:',
            dashboardError
        );

    }

}

// =====================================================
// Generate Charts
// =====================================================

function generateCharts(dataSet) {

    const modelLabels = dataSet.map(item => item.model);

    const accuracyData = dataSet.map(
        item => item.accuracy * 100
    );

    const precisionData = dataSet.map(
        item => item.precision * 100
    );

    const recallData = dataSet.map(
        item => item.recall * 100
    );

    const f1Data = dataSet.map(
        item => item.f1_score * 100
    );

    // Accuracy Chart
    new Chart(document.getElementById('accuracyChart'), {

        type: 'bar',

        data: {

            labels: modelLabels,

            datasets: [{

                label: 'Accuracy (%)',

                data: accuracyData,

                backgroundColor: 'rgba(52, 152, 219, 0.7)',

                borderColor: 'rgba(41, 128, 185, 1)',

                borderWidth: 2

            }]

        },

        options: {

            responsive: true,

            scales: {

                y: {

                    beginAtZero: true,
                    max: 100

                }

            }

        }

    });

}