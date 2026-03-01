/**
 * Algorithm Recommender System - Premium Frontend JavaScript
 * Enhanced with modern animations and interactions
 */

let currentTask = 'unknown';
let currentResult = null;
let confidenceChart = null;
let operationsChart = null;

// Wait for DOM to load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Algorithm Recommender System initialized');
    initializeEventListeners();
    initializeAnimations();
});

function initializeAnimations() {
    // Add entrance animations to cards
    const cards = document.querySelectorAll('.card');
    cards.forEach((card, index) => {
        card.style.opacity = '0';
        card.style.transform = 'translateY(20px)';
        setTimeout(() => {
            card.style.transition = 'all 0.5s cubic-bezier(0.4, 0, 0.2, 1)';
            card.style.opacity = '1';
            card.style.transform = 'translateY(0)';
        }, index * 100);
    });

    // Add parallax effect to hero section
    const hero = document.querySelector('.hero-section');
    if (hero) {
        document.addEventListener('mousemove', (e) => {
            const x = (e.clientX / window.innerWidth - 0.5) * 20;
            const y = (e.clientY / window.innerHeight - 0.5) * 20;
            hero.style.transform = `translate(${x}px, ${y}px)`;
        });
    }
}

function initializeEventListeners() {
    const elements = getElements();

    // Problem statement input with debounce
    let debounceTimer;
    elements.problemStatement.addEventListener('input', function(e) {
        clearTimeout(debounceTimer);
        debounceTimer = setTimeout(() => detectTask(e.target.value), 300);
    });

    // Task override dropdown
    elements.taskOverride.addEventListener('change', function(e) {
        if (e.target.value === 'auto') {
            detectTask(elements.problemStatement.value);
        } else {
            currentTask = e.target.value;
            showTaskDetection(e.target.value);
            showInputSection(e.target.value);
        }
    });

    // Example buttons with ripple effect
    document.querySelectorAll('.example-btn').forEach(btn => {
        btn.addEventListener('click', function(e) {
            createRipple(e, this);
            const examples = {
                sort: "I need to sort an array of integers in ascending order efficiently.",
                search: "I want to search for a specific element in an array and find its position.",
                graph: "Find the shortest path between two nodes in a weighted graph.",
                string: "I need to find multiple patterns in a text document efficiently.",
                tree: "Search for a key in a binary search tree structure."
            };
            elements.problemStatement.value = examples[this.dataset.example];
            detectTask(examples[this.dataset.example]);
        });
    });

    // Quick array buttons for sorting
    document.querySelectorAll('.quick-array').forEach(btn => {
        btn.addEventListener('click', function() {
            const input = document.getElementById('sortingArray');
            input.value = this.dataset.array;
            input.focus();
            // Add visual feedback
            input.classList.add('flash-success');
            setTimeout(() => input.classList.remove('flash-success'), 500);
        });
    });

    // Quick array buttons for search
    document.querySelectorAll('.quick-search-array').forEach(btn => {
        btn.addEventListener('click', function() {
            const input = document.getElementById('searchArray');
            input.value = this.dataset.array;
            input.focus();
            input.classList.add('flash-success');
            setTimeout(() => input.classList.remove('flash-success'), 500);
        });
    });

    // Recommendation buttons with loading animation
    document.getElementById('sortingRecommendBtn').addEventListener('click', async function(e) {
        createRipple(e, this);
        const arr = document.getElementById('sortingArray').value;
        if (!arr.trim()) {
            showError('Please enter an array');
            return;
        }
        this.disabled = true;
        this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
        await getRecommendation('sorting', { array: arr });
        this.disabled = false;
        this.innerHTML = '<i class="fas fa-magic me-2"></i>Get ML Recommendation';
    });

    document.getElementById('searchRecommendBtn').addEventListener('click', async function(e) {
        createRipple(e, this);
        const arr = document.getElementById('searchArray').value;
        if (!arr.trim()) {
            showError('Please enter an array');
            return;
        }
        this.disabled = true;
        this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
        await getRecommendation('array_search', {
            array: arr,
            target: parseFloat(document.getElementById('searchTarget').value)
        });
        this.disabled = false;
        this.innerHTML = '<i class="fas fa-magic me-2"></i>Get ML Recommendation';
    });

    document.getElementById('graphRecommendBtn').addEventListener('click', async function(e) {
        createRipple(e, this);
        this.disabled = true;
        this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
        await getRecommendation('graph_search', {
            num_nodes: parseInt(document.getElementById('numNodes').value),
            is_weighted: document.getElementById('isWeighted').checked,
            has_negative: document.getElementById('hasNegative').checked,
            has_heuristic: document.getElementById('hasHeuristic').checked,
            density: parseInt(document.getElementById('edgeDensity').value) / 100,
            start: parseInt(document.getElementById('startNode').value),
            goal: parseInt(document.getElementById('goalNode').value)
        });
        this.disabled = false;
        this.innerHTML = '<i class="fas fa-magic me-2"></i>Get ML Recommendation';
    });

    // String Search recommendation button
    const stringRecommendBtn = document.getElementById('stringRecommendBtn');
    if (stringRecommendBtn) {
        stringRecommendBtn.addEventListener('click', async function(e) {
            createRipple(e, this);
            const text = document.getElementById('stringText').value;
            const patternsStr = document.getElementById('stringPatterns').value;
            const isPrefix = document.getElementById('isPrefixQuery').checked;

            if (!text.trim()) {
                showError('Please enter text to search in');
                return;
            }
            if (!patternsStr.trim()) {
                showError('Please enter at least one pattern');
                return;
            }

            const patterns = patternsStr.split(',').map(p => p.trim()).filter(p => p);
            this.disabled = true;
            this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
            await getRecommendation('string_search', { text, patterns, is_prefix_query: isPrefix });
            this.disabled = false;
            this.innerHTML = '<i class="fas fa-magic me-2"></i>Get ML Recommendation';
        });
    }

    // Tree Search recommendation button
    const treeRecommendBtn = document.getElementById('treeRecommendBtn');
    if (treeRecommendBtn) {
        treeRecommendBtn.addEventListener('click', async function(e) {
            createRipple(e, this);
            const keysStr = document.getElementById('treeKeys').value;
            const treeType = document.querySelector('input[name="treeType"]:checked').value;

            if (!keysStr.trim()) {
                showError('Please enter keys for the tree');
                return;
            }

            const keys = keysStr.split(',').map(k => parseFloat(k.trim())).filter(k => !isNaN(k));
            if (keys.length < 2) {
                showError('Please enter at least 2 valid numbers');
                return;
            }
            this.disabled = true;
            this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Analyzing...';
            await getRecommendation('tree_search', { keys, tree_type: treeType });
            this.disabled = false;
            this.innerHTML = '<i class="fas fa-magic me-2"></i>Get ML Recommendation';
        });
    }

    // Quick string buttons
    document.querySelectorAll('.quick-string').forEach(btn => {
        btn.addEventListener('click', function() {
            document.getElementById('stringText').value = this.dataset.text;
            document.getElementById('stringPatterns').value = this.dataset.patterns;
            document.getElementById('isPrefixQuery').checked = this.dataset.prefix === 'true';
        });
    });

    // Quick tree buttons
    document.querySelectorAll('.quick-tree').forEach(btn => {
        btn.addEventListener('click', function() {
            document.getElementById('treeKeys').value = this.dataset.keys;
            const treeType = this.dataset.type;
            if (treeType === 'avl') {
                document.getElementById('treeAVL').checked = true;
            } else {
                document.getElementById('treeBST').checked = true;
            }
        });
    });

    // Range sliders with smooth updates
    document.getElementById('numNodes').addEventListener('input', function(e) {
        const value = e.target.value;
        document.getElementById('numNodesValue').textContent = value;
        document.getElementById('goalNode').max = value - 1;
        // Animate the value change
        const badge = document.getElementById('numNodesValue').parentElement;
        badge.style.transform = 'scale(1.2)';
        setTimeout(() => badge.style.transform = 'scale(1)', 200);
    });

    document.getElementById('edgeDensity').addEventListener('input', function(e) {
        const value = e.target.value;
        document.getElementById('edgeDensityValue').textContent = value;
        const badge = document.getElementById('edgeDensityValue').parentElement;
        badge.style.transform = 'scale(1.2)';
        setTimeout(() => badge.style.transform = 'scale(1)', 200);
    });

    // Weighted checkbox controls negative weights
    document.getElementById('isWeighted').addEventListener('change', function(e) {
        const negativeCheckbox = document.getElementById('hasNegative');
        if (!e.target.checked) {
            negativeCheckbox.checked = false;
            negativeCheckbox.disabled = true;
        } else {
            negativeCheckbox.disabled = false;
        }
    });

    // Execute button with enhanced animation
    document.getElementById('executeBtn').addEventListener('click', async function(e) {
        createRipple(e, this);
        if (!currentResult) return;

        let data = {};
        if (currentTask === 'sorting') {
            data = { array: document.getElementById('sortingArray').value };
        } else if (currentTask === 'array_search') {
            data = {
                array: document.getElementById('searchArray').value,
                target: parseFloat(document.getElementById('searchTarget').value)
            };
        } else if (currentTask === 'graph_search') {
            data = {
                num_nodes: parseInt(document.getElementById('numNodes').value),
                is_weighted: document.getElementById('isWeighted').checked,
                has_negative: document.getElementById('hasNegative').checked,
                has_heuristic: document.getElementById('hasHeuristic').checked,
                density: parseInt(document.getElementById('edgeDensity').value) / 100,
                start: parseInt(document.getElementById('startNode').value),
                goal: parseInt(document.getElementById('goalNode').value)
            };
        } else if (currentTask === 'string_search') {
            const patternsStr = document.getElementById('stringPatterns').value;
            data = {
                text: document.getElementById('stringText').value,
                patterns: patternsStr.split(',').map(p => p.trim()).filter(p => p),
                is_prefix_query: document.getElementById('isPrefixQuery').checked
            };
        } else if (currentTask === 'tree_search') {
            const keysStr = document.getElementById('treeKeys').value;
            const keys = keysStr.split(',').map(k => parseFloat(k.trim())).filter(k => !isNaN(k));
            data = {
                keys: keys,
                tree_type: document.querySelector('input[name="treeType"]:checked').value
            };
        }
        this.disabled = true;
        this.innerHTML = '<i class="fas fa-spinner fa-spin me-2"></i>Executing...';
        await executeAlgorithm(currentTask, data);
        this.disabled = false;
        this.innerHTML = '<i class="fas fa-play me-2"></i>Execute Algorithm';
    });

    // Enter key support
    document.getElementById('sortingArray').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') document.getElementById('sortingRecommendBtn').click();
    });

    document.getElementById('searchArray').addEventListener('keypress', function(e) {
        if (e.key === 'Enter') document.getElementById('searchRecommendBtn').click();
    });

    // Failure Mode Analysis toggle button
    const fmaToggleBtn = document.getElementById('fmaToggleBtn');
    if (fmaToggleBtn) {
        fmaToggleBtn.addEventListener('click', function() {
            fetchFailureModeAnalysis();
        });
    }
}

// Create ripple effect for buttons
function createRipple(event, button) {
    const ripple = document.createElement('span');
    const rect = button.getBoundingClientRect();
    const size = Math.max(rect.width, rect.height);
    const x = event.clientX - rect.left - size / 2;
    const y = event.clientY - rect.top - size / 2;
    
    ripple.style.cssText = `
        position: absolute;
        width: ${size}px;
        height: ${size}px;
        left: ${x}px;
        top: ${y}px;
        background: rgba(255, 255, 255, 0.3);
        border-radius: 50%;
        transform: scale(0);
        animation: ripple-animation 0.6s ease-out;
        pointer-events: none;
    `;
    
    button.style.position = 'relative';
    button.style.overflow = 'hidden';
    button.appendChild(ripple);
    
    setTimeout(() => ripple.remove(), 600);
}

// Add ripple animation to styles
const style = document.createElement('style');
style.textContent = `
    @keyframes ripple-animation {
        to {
            transform: scale(2);
            opacity: 0;
        }
    }
    .flash-success {
        animation: flash-success 0.5s ease;
    }
    @keyframes flash-success {
        0%, 100% { border-color: rgba(0,0,0,0.08); }
        50% { border-color: #11998e; box-shadow: 0 0 0 4px rgba(17, 153, 142, 0.2); }
    }
`;
document.head.appendChild(style);

function getElements() {
    return {
        problemStatement: document.getElementById('problemStatement'),
        taskDetection: document.getElementById('taskDetection'),
        taskIcon: document.getElementById('taskIcon'),
        taskLabel: document.getElementById('taskLabel'),
        taskDescription: document.getElementById('taskDescription'),
        taskOverride: document.getElementById('taskOverride'),
        inputSection: document.getElementById('inputSection'),
        sortingInput: document.getElementById('sortingInput'),
        arraySearchInput: document.getElementById('arraySearchInput'),
        graphSearchInput: document.getElementById('graphSearchInput'),
        stringSearchInput: document.getElementById('stringSearchInput'),
        treeSearchInput: document.getElementById('treeSearchInput'),
        resultsSection: document.getElementById('resultsSection'),
        loadingSpinner: document.getElementById('loadingSpinner'),
        errorAlert: document.getElementById('errorAlert'),
        errorMessage: document.getElementById('errorMessage')
    };
}

const taskInfo = {
    sorting: { icon: '🔢', label: 'Sorting', description: 'Arrange elements in order' },
    array_search: { icon: '🔍', label: 'Array Search', description: 'Find element in array' },
    graph_search: { icon: '🌐', label: 'Graph Search', description: 'Find path in graph' },
    string_search: { icon: '📝', label: 'String Search', description: 'Find patterns in text' },
    tree_search: { icon: '🌳', label: 'Tree Search', description: 'Search in tree structure' },
    unknown: { icon: '❓', label: 'Unknown', description: 'Please describe your problem' }
};

async function detectTask(problem) {
    if (!problem.trim()) {
        hideTaskDetection();
        return;
    }

    try {
        const response = await fetch('/api/detect-task', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ problem: problem })
        });
        const data = await response.json();
        currentTask = data.task;
        showTaskDetection(data.task, data.confidence, data.reasoning);
        showInputSection(data.task);
    } catch (error) {
        console.error('Task detection error:', error);
    }
}

function showTaskDetection(task, confidence = null, reasoning = null) {
    const elements = getElements();
    const info = taskInfo[task] || taskInfo.unknown;

    elements.taskIcon.textContent = info.icon;
    elements.taskLabel.textContent = info.label;

    // Show confidence if available
    let description = info.description;
    if (confidence !== null && confidence > 0) {
        const confidencePercent = (confidence * 100).toFixed(0);
        description += ` (${confidencePercent}% confidence)`;
    }
    elements.taskDescription.textContent = description;

    // Show reasoning tooltip if available
    const reasoningContainer = document.getElementById('taskReasoning');
    if (reasoningContainer && reasoning && reasoning.length > 0) {
        reasoningContainer.classList.remove('d-none');
        reasoningContainer.innerHTML = reasoning.map(r =>
            `<small class="d-block text-muted"><i class="fas fa-chevron-right me-1"></i>${r}</small>`
        ).join('');
    } else if (reasoningContainer) {
        reasoningContainer.classList.add('d-none');
    }

    elements.taskDetection.classList.remove('d-none');
    
    // Add entrance animation
    elements.taskDetection.style.animation = 'none';
    elements.taskDetection.offsetHeight; // Trigger reflow
    elements.taskDetection.style.animation = 'fadeInUp 0.5s ease';
}

function hideTaskDetection() {
    const elements = getElements();
    elements.taskDetection.classList.add('d-none');
    elements.inputSection.classList.add('d-none');
    elements.resultsSection.classList.add('d-none');
}

function showInputSection(task) {
    const elements = getElements();

    elements.sortingInput.classList.add('d-none');
    elements.arraySearchInput.classList.add('d-none');
    elements.graphSearchInput.classList.add('d-none');
    if (elements.stringSearchInput) elements.stringSearchInput.classList.add('d-none');
    if (elements.treeSearchInput) elements.treeSearchInput.classList.add('d-none');
    elements.inputSection.classList.remove('d-none');

    if (task === 'sorting') {
        elements.sortingInput.classList.remove('d-none');
    } else if (task === 'array_search') {
        elements.arraySearchInput.classList.remove('d-none');
    } else if (task === 'graph_search') {
        elements.graphSearchInput.classList.remove('d-none');
    } else if (task === 'string_search' && elements.stringSearchInput) {
        elements.stringSearchInput.classList.remove('d-none');
    } else if (task === 'tree_search' && elements.treeSearchInput) {
        elements.treeSearchInput.classList.remove('d-none');
    }

    elements.resultsSection.classList.add('d-none');
    document.getElementById('executionResult').classList.add('d-none');
}

async function getRecommendation(task, data) {
    showLoading();
    hideError();

    const endpoints = {
        sorting: '/api/recommend/sorting',
        array_search: '/api/recommend/array-search',
        graph_search: '/api/recommend/graph-search',
        string_search: '/api/recommend/string-search',
        tree_search: '/api/recommend/tree-search'
    };

    try {
        const response = await fetch(endpoints[task], {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Failed to get recommendation');
        }

        hideLoading();
        currentResult = result;
        displayResults(task, result);

    } catch (error) {
        hideLoading();
        showError(error.message);
    }
}

async function executeAlgorithm(task, data) {
    showLoading();

    const endpoints = {
        sorting: '/api/execute/sorting',
        array_search: '/api/execute/array-search',
        graph_search: '/api/execute/graph-search',
        string_search: '/api/execute/string-search',
        tree_search: '/api/execute/tree-search'
    };

    try {
        const response = await fetch(endpoints[task], {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Execution failed');
        }

        hideLoading();
        displayExecutionResult(task, result);

    } catch (error) {
        hideLoading();
        showError(error.message);
    }
}

function displayResults(task, result) {
    const elements = getElements();
    elements.resultsSection.classList.remove('d-none');
    document.getElementById('executionResult').classList.add('d-none');

    // Algorithm name and confidence with typewriter effect
    const algoName = result.algorithm_display || result.algorithm.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    typeWriterEffect('recommendedAlgo', algoName);

    const topConfidence = result.probabilities ? Math.max(...Object.values(result.probabilities)) * 100 : 0;
    document.getElementById('confidenceValue').textContent = `${topConfidence.toFixed(1)}%`;

    document.getElementById('explanation').textContent = result.explanation || 'No explanation available.';

    // Display features
    displayFeatures(result.features || {});

    // Display input statistics
    displayInputStats(result.array_stats || result.graph_stats || result.string_stats || result.tree_stats || {});

    // Display reasoning
    displayReasoning(result.detailed_reasoning || []);

    // Display validity analysis
    displayValidityAnalysis(result.constraint_analysis || {}, result.algorithm);

    // Display confidence chart
    displayConfidenceChart(result.probabilities || {});

    // Display feature importance
    displayFeatureImportance(result.feature_importance || {});

    // Display competitive analysis
    displayCompetitiveAnalysis(result.comparison_table || [], result.benchmark_results, result.relative_speedup);

    // Scroll to results with smooth animation
    setTimeout(() => {
        elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
}

// Typewriter effect for algorithm name
function typeWriterEffect(elementId, text) {
    const element = document.getElementById(elementId);
    element.textContent = '';
    let i = 0;
    const speed = 50;
    
    function type() {
        if (i < text.length) {
            element.textContent += text.charAt(i);
            i++;
            setTimeout(type, speed);
        }
    }
    
    type();
}

function displayFeatures(features) {
    const grid = document.getElementById('featuresGrid');
    grid.innerHTML = '';

    for (const [key, value] of Object.entries(features)) {
        const col = document.createElement('div');
        col.className = 'col-6';
        col.innerHTML = `
            <div class="feature-card">
                <div class="label">${key}</div>
                <div class="value">${value}</div>
            </div>
        `;
        grid.appendChild(col);
    }
}

function displayInputStats(stats) {
    const grid = document.getElementById('inputStatsGrid');
    grid.innerHTML = '';

    const labels = {
        count: 'Array Size', min: 'Min Value', max: 'Max Value', mean: 'Mean',
        sortedness_percent: 'Sortedness', duplicate_percent: 'Duplicates',
        num_nodes: 'Nodes', num_edges: 'Edges', density_percent: 'Density',
        // String search stats
        text_length: 'Text Length', num_patterns: 'Patterns',
        avg_pattern_length: 'Avg Pattern Len', max_pattern_length: 'Max Pattern Len',
        min_pattern_length: 'Min Pattern Len',
        unique_chars_text: 'Unique Chars (Text)', unique_chars_patterns: 'Unique Chars (Patterns)',
        is_prefix_query: 'Prefix Mode',
        // Tree search stats
        num_keys: 'Tree Size', tree_height: 'Tree Height',
        optimal_height: 'Optimal Height', height_overhead: 'Height Overhead',
        balance_factor: 'Balance Factor', tree_type: 'Tree Type',
        min_key: 'Min Key', max_key: 'Max Key', key_range: 'Key Range'
    };

    const importantStats = [
        'count', 'min', 'max', 'mean', 'sortedness_percent', 'duplicate_percent',
        'num_nodes', 'num_edges', 'density_percent',
        'text_length', 'num_patterns', 'avg_pattern_length', 'max_pattern_length',
        'unique_chars_text', 'is_prefix_query',
        'num_keys', 'tree_height', 'optimal_height', 'height_overhead',
        'balance_factor', 'tree_type', 'min_key', 'max_key', 'key_range'
    ];

    for (const key of importantStats) {
        if (stats[key] !== undefined) {
            const col = document.createElement('div');
            col.className = 'col-6';
            let val = stats[key];
            if (typeof val === 'boolean') {
                val = val ? 'Yes' : 'No';
            } else if (typeof val === 'number') {
                val = Number.isInteger(val) ? val.toString() : val.toFixed(key.includes('percent') || key === 'balance_factor' ? (key === 'balance_factor' ? 4 : 1) : 2);
            }
            if (key.includes('percent')) val += '%';
            col.innerHTML = `
                <div class="feature-card">
                    <div class="label">${labels[key] || key}</div>
                    <div class="value">${val}</div>
                </div>
            `;
            grid.appendChild(col);
        }
    }
}

function displayReasoning(reasoning) {
    const tbody = document.getElementById('reasoningBody');
    tbody.innerHTML = '';

    if (!reasoning || reasoning.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="text-center text-muted">No reasoning data available</td></tr>';
        return;
    }

    const weightColors = { CRITICAL: 'danger', HIGH: 'warning', MEDIUM: 'info', LOW: 'secondary', INFO: 'primary' };

    for (const item of reasoning) {
        const tr = document.createElement('tr');
        const weightColor = weightColors[item.weight] || 'secondary';
        tr.innerHTML = `
            <td><strong>${item.factor}</strong></td>
            <td>${item.observation}</td>
            <td><small>${item.impact}</small></td>
            <td><span class="badge bg-${weightColor}">${item.weight}</span></td>
        `;
        tbody.appendChild(tr);
    }
}

function displayValidityAnalysis(constraints, selectedAlgo) {
    const container = document.getElementById('validityAnalysis');
    container.innerHTML = '';

    if (!constraints || Object.keys(constraints).length === 0) {
        container.innerHTML = '<p class="text-muted">No constraint analysis available</p>';
        return;
    }

    for (const [algo, info] of Object.entries(constraints)) {
        const algoDisplay = algo.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        const isSelected = algo === selectedAlgo;

        const card = document.createElement('div');
        card.className = `validity-item mb-2 p-2 rounded ${info.valid ? 'bg-success-subtle' : 'bg-danger-subtle'} ${isSelected ? 'border border-primary border-2' : ''}`;
        card.innerHTML = `
            <div class="d-flex align-items-center">
                <i class="fas ${info.valid ? 'fa-check-circle text-success' : 'fa-times-circle text-danger'} me-2"></i>
                <div class="flex-grow-1">
                    <strong>${algoDisplay}</strong> ${isSelected ? '<span class="badge bg-primary ms-1">SELECTED</span>' : ''}
                    <div><small class="text-muted">${info.reason}</small></div>
                </div>
            </div>
        `;
        container.appendChild(card);
    }
}

function displayConfidenceChart(probabilities) {
    const canvas = document.getElementById('confidenceChartCanvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    if (confidenceChart) {
        confidenceChart.destroy();
    }

    if (!probabilities || Object.keys(probabilities).length === 0) {
        return;
    }

    const labels = Object.keys(probabilities).map(k => k.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()));
    const data = Object.values(probabilities).map(v => (v * 100).toFixed(1));
    const colors = ['#667eea', '#764ba2', '#f5576c', '#4facfe', '#00f2fe'];

    confidenceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Confidence %',
                data: data,
                backgroundColor: colors.slice(0, labels.length),
                borderRadius: 8
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            plugins: { legend: { display: false } },
            scales: {
                x: {
                    beginAtZero: true,
                    max: 100,
                    ticks: { callback: v => v + '%' }
                }
            },
            animation: {
                duration: 1000,
                easing: 'easeOutQuart'
            }
        }
    });
}

function displayFeatureImportance(importance) {
    const container = document.getElementById('featureImportanceChart');
    container.innerHTML = '';

    if (!importance || Object.keys(importance).length === 0) {
        container.innerHTML = '<p class="text-muted">Feature importance data not available</p>';
        return;
    }

    const sorted = Object.entries(importance).sort((a, b) => b[1] - a[1]).slice(0, 10);
    const maxVal = Math.max(...sorted.map(x => x[1]));

    sorted.forEach(([feature, value], index) => {
        const pct = (value / maxVal * 100).toFixed(0);
        const bar = document.createElement('div');
        bar.className = 'mb-2';
        bar.style.animation = 'fadeInLeft 0.5s ease';
        bar.style.animationDelay = `${index * 0.1}s`;
        bar.style.animationFillMode = 'both';
        bar.innerHTML = `
            <div class="d-flex justify-content-between mb-1">
                <small>${feature.replace(/_/g, ' ')}</small>
                <small>${(value * 100).toFixed(1)}%</small>
            </div>
            <div class="progress" style="height: 8px;">
                <div class="progress-bar bg-info" style="width: 0%; transition: width 1s ease ${index * 0.1}s;" data-width="${pct}%"></div>
            </div>
        `;
        container.appendChild(bar);
    });
    
    // Animate progress bars
    setTimeout(() => {
        container.querySelectorAll('.progress-bar').forEach(bar => {
            bar.style.width = bar.dataset.width;
        });
    }, 100);
}

function displayCompetitiveAnalysis(comparisonTable, benchmarkResults, relativeSpeedup) {
    const tbody = document.getElementById('comparisonTableBody');
    const benchmarkSection = document.getElementById('benchmarkSection');
    const benchmarkCards = document.getElementById('benchmarkCards');
    const speedupBadge = document.getElementById('speedupBadge');
    const speedupText = document.getElementById('speedupText');

    // Clear previous data
    if (tbody) tbody.innerHTML = '';
    if (benchmarkCards) benchmarkCards.innerHTML = '';

    // Handle empty comparison table
    if (!comparisonTable || comparisonTable.length === 0) {
        if (tbody) {
            tbody.innerHTML = '<tr><td colspan="5" class="text-center text-muted py-3">No comparison data available</td></tr>';
        }
        if (benchmarkSection) benchmarkSection.classList.add('d-none');
        return;
    }

    // Populate comparison table
    const maxOps = Math.max(...comparisonTable.map(c => c.est_ops));

    comparisonTable.forEach((item, index) => {
        const tr = document.createElement('tr');
        tr.style.animation = 'fadeInUp 0.5s ease';
        tr.style.animationDelay = `${index * 0.1}s`;
        tr.style.animationFillMode = 'both';
        
        const algoDisplay = item.algorithm.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        const isSelected = item.is_selected;
        const opsPercent = (item.est_ops / maxOps * 100).toFixed(0);

        // Determine row styling
        if (isSelected) {
            tr.className = 'table-success';
        }

        // Format complexity
        let complexityHtml = item.complexity || 'N/A';
        complexityHtml = complexityHtml
            .replace(/\$O\((.*?)\)\$/g, '<code class="bg-light px-2 py-1 rounded">O($1)</code>')
            .replace(/\\log/g, 'log')
            .replace(/\\sqrt\{n\}/g, '√n')
            .replace(/\^2/g, '²');

        tr.innerHTML = `
            <td>
                <strong>${algoDisplay}</strong>
                ${isSelected ? '<span class="badge bg-success ms-2"><i class="fas fa-check me-1"></i>SELECTED</span>' : ''}
            </td>
            <td>
                <div class="d-flex align-items-center">
                    <span class="me-2 fw-semibold">${item.est_ops.toLocaleString()}</span>
                    <div class="progress flex-grow-1" style="height: 6px; max-width: 100px;">
                        <div class="progress-bar ${isSelected ? 'bg-success' : 'bg-secondary'}" style="width: ${opsPercent}%"></div>
                    </div>
                </div>
            </td>
            <td>${complexityHtml}</td>
            <td><span class="badge bg-${getComplexityColor(item.complexity_class)}-subtle text-${getComplexityColor(item.complexity_class)}">${item.complexity_class || 'Unknown'}</span></td>
            <td>
                ${isSelected
                    ? '<span class="badge bg-success"><i class="fas fa-trophy me-1"></i>Best Choice</span>'
                    : '<span class="badge bg-secondary">Alternative</span>'}
            </td>
        `;
        tbody.appendChild(tr);
    });

    // Create operations bar chart
    displayOperationsChart(comparisonTable);

    // Display benchmark results if available
    if (benchmarkResults && benchmarkResults.length > 0) {
        benchmarkSection.classList.remove('d-none');

        benchmarkResults.forEach((result, index) => {
            const algoDisplay = result.algorithm.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
            const isSelected = result.is_selected;
            const timeMs = (result.execution_time_ns / 1000000).toFixed(4);
            const timeUs = (result.execution_time_ns / 1000).toFixed(2);

            const card = document.createElement('div');
            card.className = 'col-md-4';
            card.style.animation = 'scaleIn 0.5s ease';
            card.style.animationDelay = `${index * 0.1}s`;
            card.style.animationFillMode = 'both';
            card.innerHTML = `
                <div class="card h-100 ${isSelected ? 'border-success border-2' : 'border-light'}">
                    <div class="card-body text-center">
                        <h6 class="card-title ${isSelected ? 'text-success' : ''}">${algoDisplay}</h6>
                        <h3 class="mb-1 ${isSelected ? 'text-success' : 'text-dark'}">${timeUs} μs</h3>
                        <small class="text-muted">${result.execution_time_ns.toLocaleString()} ns</small>
                        ${isSelected ? '<div class="mt-2"><span class="badge bg-success">RECOMMENDED</span></div>' : ''}
                        ${index === 0 && !isSelected ? '<div class="mt-2"><span class="badge bg-warning text-dark">FASTEST</span></div>' : ''}
                    </div>
                </div>
            `;
            benchmarkCards.appendChild(card);
        });

        // Show relative speedup
        if (relativeSpeedup) {
            speedupBadge.classList.remove('d-none');
            speedupText.textContent = relativeSpeedup;

            // Change color based on whether recommended was faster or slower
            const badge = speedupBadge.querySelector('.badge');
            if (relativeSpeedup.includes('Runner-up was')) {
                badge.className = 'badge bg-warning text-dark fs-6 px-4 py-2';
            } else {
                badge.className = 'badge bg-success fs-6 px-4 py-2';
            }
        } else {
            speedupBadge.classList.add('d-none');
        }
    } else {
        benchmarkSection.classList.add('d-none');
    }
}

function getComplexityColor(complexityClass) {
    const colors = {
        'Constant': 'success',
        'Logarithmic': 'success',
        'Sublinear': 'info',
        'Linear': 'primary',
        'Linearithmic': 'warning',
        'Quadratic': 'danger',
        'Polynomial': 'danger',
        'Exponential': 'danger'
    };
    return colors[complexityClass] || 'secondary';
}

function displayOperationsChart(comparisonTable) {
    const canvas = document.getElementById('operationsChartCanvas');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');

    if (operationsChart) {
        operationsChart.destroy();
    }

    if (!comparisonTable || comparisonTable.length === 0) {
        return;
    }

    const labels = comparisonTable.map(c => c.algorithm.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()));
    const data = comparisonTable.map(c => c.est_ops);
    const backgroundColors = comparisonTable.map(c => c.is_selected ? '#198754' : '#6c757d');
    const borderColors = comparisonTable.map(c => c.is_selected ? '#146c43' : '#565e64');

    operationsChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Estimated Operations',
                data: data,
                backgroundColor: backgroundColors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 6
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { display: false },
                title: {
                    display: true,
                    text: 'Estimated Operations (Lower is Better)',
                    font: { size: 14, weight: 'bold' }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.parsed.y.toLocaleString()} operations`;
                        }
                    }
                }
            },
            scales: {
                y: {
                    beginAtZero: true,
                    title: {
                        display: true,
                        text: 'Operations'
                    },
                    ticks: {
                        callback: function(value) {
                            return value.toLocaleString();
                        }
                    }
                },
                x: {
                    title: {
                        display: true,
                        text: 'Algorithm'
                    }
                }
            },
            animation: {
                duration: 1000,
                easing: 'easeOutQuart'
            }
        }
    });
}

function displayExecutionResult(task, result) {
    const container = document.getElementById('executionResult');
    const content = document.getElementById('executionContent');
    container.classList.remove('d-none');

    let html = '';

    if (task === 'sorting') {
        const arrStr = result.result ? result.result.join(', ') : 'Error';
        html = `
            <div class="p-3 bg-light rounded">
                <strong>Sorted Array:</strong><br>
                <code class="fs-6">[${arrStr}]${result.truncated ? '...' : ''}</code>
            </div>
        `;
    } else if (task === 'array_search') {
        if (result.found) {
            html = `
                <div class="p-3 bg-success-subtle rounded">
                    <i class="fas fa-check-circle text-success me-2"></i>
                    <strong>Found at index ${result.index}</strong>
                </div>
            `;
        } else {
            html = `
                <div class="p-3 bg-warning-subtle rounded">
                    <i class="fas fa-times-circle text-warning me-2"></i>
                    <strong>Element not found</strong>
                </div>
            `;
        }
    } else if (task === 'graph_search') {
        if (result.found && result.path) {
            html = `
                <div class="p-3 bg-success-subtle rounded">
                    <i class="fas fa-route text-success me-2"></i>
                    <strong>Path:</strong> ${result.path.join(' → ')}<br>
                    <strong>Cost:</strong> ${result.cost ? result.cost.toFixed(2) : 'N/A'}
                </div>
            `;
        } else {
            html = `
                <div class="p-3 bg-warning-subtle rounded">
                    <i class="fas fa-times-circle text-warning me-2"></i>
                    <strong>No path found</strong>
                </div>
            `;
        }
    } else if (task === 'string_search') {
        const totalMatches = result.total_matches || 0;
        const algoName = (result.algorithm || '').replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        let resultsHtml = '';
        if (result.results) {
            for (const [pattern, positions] of Object.entries(result.results)) {
                const posStr = positions && positions.length > 0
                    ? positions.slice(0, 20).join(', ') + (positions.length > 20 ? '...' : '')
                    : 'Not found';
                resultsHtml += `
                    <div class="mb-2">
                        <span class="badge bg-info me-2">"${pattern}"</span>
                        <span class="${positions && positions.length > 0 ? 'text-success' : 'text-warning'}">
                            ${positions && positions.length > 0 ? `Found ${positions.length} time(s) at positions: ${posStr}` : 'Not found'}
                        </span>
                    </div>
                `;
            }
        }
        html = `
            <div class="p-3 ${totalMatches > 0 ? 'bg-success-subtle' : 'bg-warning-subtle'} rounded">
                <div class="mb-2">
                    <i class="fas ${totalMatches > 0 ? 'fa-check-circle text-success' : 'fa-times-circle text-warning'} me-2"></i>
                    <strong>${totalMatches} total match(es)</strong> using <strong>${algoName}</strong>
                </div>
                ${resultsHtml}
            </div>
        `;
    } else if (task === 'tree_search') {
        const algoName = (result.algorithm || '').replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        if (result.found) {
            html = `
                <div class="p-3 bg-success-subtle rounded">
                    <i class="fas fa-check-circle text-success me-2"></i>
                    <strong>Key ${result.key} found!</strong><br>
                    <small class="text-muted">Algorithm: ${algoName} | Comparisons: ${result.comparisons || 'N/A'}</small>
                </div>
            `;
        } else {
            html = `
                <div class="p-3 bg-warning-subtle rounded">
                    <i class="fas fa-times-circle text-warning me-2"></i>
                    <strong>Key ${result.key} not found</strong><br>
                    <small class="text-muted">Algorithm: ${algoName} | Comparisons: ${result.comparisons || 'N/A'}</small>
                </div>
            `;
        }
    }

    if (result.explanation) {
        html += `<div class="mt-2 text-muted"><small><i class="fas fa-info-circle me-1"></i>${result.explanation}</small></div>`;
    }

    content.innerHTML = html;
    container.scrollIntoView({ behavior: 'smooth' });
}

function showLoading() {
    document.getElementById('loadingSpinner').classList.remove('d-none');
}

function hideLoading() {
    document.getElementById('loadingSpinner').classList.add('d-none');
}

function showError(message) {
    const alert = document.getElementById('errorAlert');
    document.getElementById('errorMessage').textContent = message;
    alert.classList.remove('d-none');
    document.getElementById('resultsSection').classList.add('d-none');
    
    // Add shake animation to error
    alert.style.animation = 'shake 0.5s ease';
    setTimeout(() => {
        alert.style.animation = '';
    }, 500);
}

// Add shake animation
const shakeStyle = document.createElement('style');
shakeStyle.textContent = `
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        10%, 30%, 50%, 70%, 90% { transform: translateX(-5px); }
        20%, 40%, 60%, 80% { transform: translateX(5px); }
    }
`;
document.head.appendChild(shakeStyle);

function hideError() {
    document.getElementById('errorAlert').classList.add('d-none');
}

async function fetchFailureModeAnalysis() {
    const section = document.getElementById('failureModeSection');
    const content = document.getElementById('failureModeContent');
    const toggleBtn = document.getElementById('fmaToggleBtn');

    if (!section || !content) return;

    // Toggle visibility
    if (!section.classList.contains('d-none')) {
        section.classList.add('d-none');
        toggleBtn.innerHTML = '<i class="fas fa-flask me-1"></i> Analyze Constraints';
        return;
    }

    // Show loading state
    section.classList.remove('d-none');
    content.innerHTML = `
        <div class="text-center text-muted py-4">
            <i class="fas fa-spinner fa-spin fa-2x mb-3"></i>
            <p>Analyzing constraint enforcement...</p>
        </div>
    `;
    toggleBtn.innerHTML = '<i class="fas fa-times me-1"></i> Hide Analysis';

    // Build request data based on current task
    let inputData = {};

    if (currentTask === 'sorting') {
        inputData = { array: document.getElementById('sortingArray')?.value || '5, 2, 8, 1, 9' };
    } else if (currentTask === 'array_search') {
        inputData = {
            array: document.getElementById('searchArray')?.value || '5, 2, 8, 1, 9',
            target: parseFloat(document.getElementById('searchTarget')?.value || 5)
        };
    } else if (currentTask === 'graph_search') {
        inputData = {
            num_nodes: parseInt(document.getElementById('numNodes')?.value || 10),
            is_weighted: document.getElementById('isWeighted')?.checked ?? true,
            has_negative: document.getElementById('hasNegative')?.checked ?? false,
            has_heuristic: document.getElementById('hasHeuristic')?.checked ?? false,
            density: parseInt(document.getElementById('edgeDensity')?.value || 30) / 100
        };
    } else if (currentTask === 'string_search') {
        const patternsStr = document.getElementById('stringPatterns')?.value || 'world';
        inputData = {
            text: document.getElementById('stringText')?.value || 'hello world',
            patterns: patternsStr.split(',').map(p => p.trim()).filter(p => p),
            is_prefix_query: document.getElementById('isPrefixQuery')?.checked ?? false
        };
    } else if (currentTask === 'tree_search') {
        const keysStr = document.getElementById('treeKeys')?.value || '1, 2, 3, 4, 5';
        inputData = {
            keys: keysStr.split(',').map(k => parseFloat(k.trim())).filter(k => !isNaN(k)),
            tree_type: document.querySelector('input[name="treeType"]:checked')?.value || 'bst'
        };
    }

    try {
        const response = await fetch('/api/failure-mode', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ task: currentTask, data: inputData })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Failed to analyze constraints');
        }

        // Render the failure mode analysis
        renderFailureModeAnalysis(content, result);

    } catch (error) {
        content.innerHTML = `
            <div class="alert alert-danger mb-0">
                <i class="fas fa-exclamation-circle me-2"></i>
                ${error.message}
            </div>
        `;
    }
}

function renderFailureModeAnalysis(container, result) {
    const formatAlgo = (algo) => (algo || 'N/A').replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());

    const unconstrained = formatAlgo(result.unconstrained_algorithm);
    const corrected = formatAlgo(result.corrected_algorithm);
    const violated = result.constraint_violated;

    let html = `
        <div class="mb-3 p-3 bg-light rounded">
            <small class="text-muted d-block mb-2"><i class="fas fa-database me-1"></i> Input</small>
            <strong>${result.input_description || 'No input description'}</strong>
        </div>

        <div class="row g-3 mb-3">
            <div class="col-md-6">
                <div class="p-3 rounded h-100 ${violated ? 'bg-danger-subtle border border-danger' : 'bg-secondary-subtle'}">
                    <small class="text-muted d-block mb-1">
                        <i class="fas fa-robot me-1"></i> ML Prediction (Without Constraints)
                    </small>
                    <h5 class="mb-0 ${violated ? 'text-danger' : ''}">
                        ${violated ? '<i class="fas fa-times-circle me-1"></i>' : '<i class="fas fa-check-circle me-1 text-success"></i>'}
                        ${unconstrained}
                    </h5>
                    ${violated ? '<span class="badge bg-danger mt-2">INVALID</span>' : '<span class="badge bg-success mt-2">VALID</span>'}
                </div>
            </div>
            <div class="col-md-6">
                <div class="p-3 bg-success-subtle rounded border border-success h-100">
                    <small class="text-muted d-block mb-1">
                        <i class="fas fa-shield-alt me-1"></i> After Constraint Enforcement
                    </small>
                    <h5 class="mb-0 text-success">
                        <i class="fas fa-check-circle me-1"></i>
                        ${corrected}
                    </h5>
                    <span class="badge bg-success mt-2">GUARANTEED CORRECT</span>
                </div>
            </div>
        </div>
    `;

    if (violated && result.invalid_reason) {
        html += `
            <div class="alert alert-danger mb-3">
                <h6 class="alert-heading"><i class="fas fa-exclamation-triangle me-2"></i>Why ML Choice Was Invalid</h6>
                <p class="mb-0">${result.invalid_reason}</p>
            </div>
        `;
    }

    if (result.explanation) {
        html += `
            <div class="alert ${violated ? 'alert-success' : 'alert-info'} mb-3">
                <h6 class="alert-heading"><i class="fas fa-info-circle me-2"></i>Constraint System Action</h6>
                <p class="mb-0">${result.explanation}</p>
            </div>
        `;
    }

    // Show valid algorithms
    if (result.valid_algorithms && result.valid_algorithms.length > 0) {
        html += `
            <div class="mt-3">
                <small class="text-muted d-block mb-2"><i class="fas fa-list-check me-1"></i> Valid Algorithms for This Input</small>
                <div class="d-flex flex-wrap gap-2">
                    ${result.valid_algorithms.map(algo => {
                        const isSelected = algo === result.corrected_algorithm;
                        return `<span class="badge ${isSelected ? 'bg-success' : 'bg-secondary'}">${isSelected ? '<i class="fas fa-star me-1"></i>' : ''}${formatAlgo(algo)}</span>`;
                    }).join('')}
                </div>
            </div>
        `;
    }

    // Educational note
    html += `
        <div class="mt-4 p-3 bg-info-subtle rounded border border-info">
            <h6 class="text-info"><i class="fas fa-graduation-cap me-2"></i>Why This Matters</h6>
            <p class="mb-0 small">
                Pure ML models optimize for performance but may recommend algorithms that
                <strong>violate correctness constraints</strong>. Our hybrid system ensures
                the selected algorithm is <strong>always theoretically valid</strong> for the given input.
            </p>
        </div>
    `;

    container.innerHTML = html;
}
