@extends('layouts.app')

@section('assets')
    @vite(['resources/css/camp.css', 'resources/js/camp.js'])
@endsection

@section('content')
<div class="camp-form-container">

    <!-- Header -->
    <header class="camp-form-header">
        <div class="form-title-group">
            <h1 class="page-title">Add New Actor</h1>
            <p class="camp-subtitle">Register a new actor profile into the database</p>
        </div>
    </header>

    <!-- Error Alert Banner -->
    @if ($errors->any())
        <div class="alert-danger">
            <div class="alert-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <circle cx="12" cy="12" r="10"/>
                    <line x1="12" y1="8" x2="12" y2="12"/>
                    <line x1="12" y1="16" x2="12.01" y2="16"/>
                </svg>
            </div>
            <div class="alert-content">
                <strong>Please correct the following errors:</strong>
                <ul>
                    @foreach ($errors->all() as $error)
                        <li>{{ $error }}</li>
                    @endforeach
                </ul>
            </div>
        </div>
    @endif

    <!-- Add Actor Form -->
    <form id="createActorForm" method="POST" action="{{ route('camp.store') }}" enctype="multipart/form-data" class="camp-form-card">
        @csrf

        <div class="form-grid">
            <!-- Full Name (Required) -->
            <div class="form-group full-width">
                <label for="full_name" class="form-label">
                    Full Name <span class="required-star">*</span>
                </label>
                <input 
                    type="text" 
                    id="full_name" 
                    name="full_name" 
                    class="form-input @error('full_name') input-error @enderror" 
                    placeholder="e.g. Bayu Eko Moektito" 
                    value="{{ old('full_name') }}" 
                    required 
                    autocomplete="off"
                >
                @error('full_name')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Gender -->
            <div class="form-group">
                <label class="form-label">Gender</label>
                <div class="radio-group">
                    <label class="radio-card">
                        <input 
                            type="radio" 
                            name="gender" 
                            value="Male" 
                            class="radio-input"
                            {{ old('gender', 'Male') === 'Male' ? 'checked' : '' }}
                        >
                        <span class="radio-label-text">Male</span>
                    </label>
                    <label class="radio-card">
                        <input 
                            type="radio" 
                            name="gender" 
                            value="Female" 
                            class="radio-input"
                            {{ old('gender') === 'Female' ? 'checked' : '' }}
                        >
                        <span class="radio-label-text">Female</span>
                    </label>
                </div>
                @error('gender')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Birth Date -->
            <div class="form-group">
                <label for="birth_date" class="form-label">Birth Date</label>
                <input 
                    type="date" 
                    id="birth_date" 
                    name="birth_date" 
                    class="form-input @error('birth_date') input-error @enderror" 
                    max="{{ date('Y-m-d') }}" 
                    value="{{ old('birth_date') }}"
                >
                @error('birth_date')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Birth Place -->
            <div class="form-group">
                <label for="birth_place" class="form-label">Birth Place</label>
                <input 
                    type="text" 
                    id="birth_place" 
                    name="birth_place" 
                    class="form-input @error('birth_place') input-error @enderror" 
                    placeholder="e.g. Malang, Jawa Timur" 
                    value="{{ old('birth_place') }}"
                >
                @error('birth_place')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Age -->
            <div class="form-group">
                <label for="age" class="form-label">
                    Age
                    <span class="label-hint">(auto-calculates from Birth Date)</span>
                </label>
                <input 
                    type="number" 
                    id="age" 
                    name="age" 
                    class="form-input @error('age') input-error @enderror" 
                    placeholder="e.g. 31" 
                    min="0" 
                    max="150" 
                    value="{{ old('age') }}"
                >
                @error('age')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Primary Profile Photo -->
            <div class="form-group full-width">
                <label for="photo" class="form-label">
                    Primary Profile Photo
                    <span class="label-hint">(.jpg, .jpeg, .png)</span>
                </label>
                <input 
                    type="file" 
                    id="photo" 
                    name="photo" 
                    class="form-file-input @error('photo') input-error @enderror" 
                    accept=".jpg,.jpeg,.png"
                >
                <div id="photoPreviewContainer" class="photo-preview-wrap" style="display: none;">
                    <img id="photoPreviewImg" src="" alt="Profile Photo Preview" class="photo-preview-thumb">
                    <span class="photo-preview-name" id="photoPreviewName"></span>
                </div>
                @error('photo')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Biography -->
            <div class="form-group full-width">
                <label for="biography" class="form-label">Biography</label>
                <textarea 
                    id="biography" 
                    name="biography" 
                    class="form-textarea @error('biography') input-error @enderror" 
                    rows="4" 
                    placeholder="Enter actor biography..."
                >{{ old('biography') }}</textarea>
                @error('biography')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Instagram -->
            <div class="form-group">
                <label for="instagram" class="form-label">Instagram URL</label>
                <input 
                    type="url" 
                    id="instagram" 
                    name="instagram" 
                    class="form-input @error('instagram') input-error @enderror" 
                    placeholder="https://www.instagram.com/username" 
                    value="{{ old('instagram') }}"
                >
                @error('instagram')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Wikipedia -->
            <div class="form-group">
                <label for="wikipedia" class="form-label">Wikipedia URL</label>
                <input 
                    type="url" 
                    id="wikipedia" 
                    name="wikipedia" 
                    class="form-input @error('wikipedia') input-error @enderror" 
                    placeholder="https://id.wikipedia.org/wiki/Actor_Name" 
                    value="{{ old('wikipedia') }}"
                >
                @error('wikipedia')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- IMDb -->
            <div class="form-group full-width">
                <label for="imdb" class="form-label">IMDb URL</label>
                <input 
                    type="url" 
                    id="imdb" 
                    name="imdb" 
                    class="form-input @error('imdb') input-error @enderror" 
                    placeholder="https://www.imdb.com/name/nm1234567/" 
                    value="{{ old('imdb') }}"
                >
                @error('imdb')
                    <span class="field-error-msg">{{ $message }}</span>
                @enderror
            </div>

            <!-- Initial Filmography & Character Roles (Optional) -->
            <div class="form-group full-width">
                <div class="filmography-builder-header">
                    <div>
                        <label class="form-label">Filmography &amp; Character Roles <span class="label-hint">(Optional - stored directly in MySQL)</span></label>
                    </div>
                    <button type="button" class="btn-secondary btn-sm" id="btnAddFilmographyRow">+ Add Movie Role</button>
                </div>

                @php
                    $oldFilmography = old('filmography', [['movie_title' => '', 'release_year' => '', 'genre' => '', 'character_name' => '']]);
                @endphp
                <div id="filmographyRowsContainer" class="filmography-rows-container">
                    @foreach($oldFilmography as $idx => $filmRow)
                        <div class="filmography-form-row" data-row-index="{{ $idx }}">
                            <input
                                type="text"
                                name="filmography[{{ $idx }}][movie_title]"
                                class="form-input"
                                placeholder="Movie Title (e.g. Yowis Ben)"
                                value="{{ $filmRow['movie_title'] ?? '' }}"
                            >
                            <input
                                type="text"
                                name="filmography[{{ $idx }}][character_name]"
                                class="form-input"
                                placeholder="Character Role (e.g. Bayu)"
                                value="{{ $filmRow['character_name'] ?? '' }}"
                            >
                            <input
                                type="number"
                                name="filmography[{{ $idx }}][release_year]"
                                class="form-input"
                                placeholder="Year (e.g. 2018)"
                                min="1900"
                                max="2100"
                                value="{{ $filmRow['release_year'] ?? '' }}"
                            >
                            <input
                                type="text"
                                name="filmography[{{ $idx }}][genre]"
                                class="form-input"
                                placeholder="Genre (optional)"
                                value="{{ $filmRow['genre'] ?? '' }}"
                            >
                            <button type="button" class="btn-action btn-delete js-remove-filmography-row" title="Remove row">&times;</button>
                        </div>
                    @endforeach
                </div>
            </div>
        </div>

        <div class="form-actions">
            <a href="{{ route('camp.index') }}" class="btn-secondary">Cancel</a>
            <button type="button" class="btn-primary" id="btnTriggerCreateConfirm">
                Add Actor
            </button>
        </div>
    </form>

</div>

<!-- Create Confirmation Modal -->
<div class="camp-modal-backdrop" id="createConfirmModal" style="display: none;">
    <div class="camp-modal-dialog" role="dialog" aria-modal="true">
        <div class="modal-header">
            <div class="modal-icon info-icon">
                <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"/>
                    <line x1="12" y1="16" x2="12" y2="12"/>
                    <line x1="12" y1="8" x2="12.01" y2="8"/>
                </svg>
            </div>
            <h3 class="modal-title">Confirm New Actor</h3>
        </div>

        <div class="modal-body">
            <p class="modal-prompt">Are you sure you want to add this actor?</p>
        </div>

        <div class="modal-actions">
            <button type="button" class="btn-modal btn-cancel" id="btnCancelCreate">Cancel</button>
            <button type="button" class="btn-modal btn-primary" id="btnProceedCreate">Confirm</button>
        </div>
    </div>
</div>
@endsection
