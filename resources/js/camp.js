/**
 * IndoLens - Camp Administration Module
 * Handles client-side confirmations, face image previews, age calculation, and modal workflows.
 */

document.addEventListener('DOMContentLoaded', () => {
    CampManager.init();
});

const CampManager = {
    init() {
        this.initDeleteActorModal();
        this.initCreateConfirmation();
        this.initEditConfirmation();
        this.initFaceImageManagement();
        this.initAgeCalculator();
        this.initPhotoPreview();
        this.initFilmographyBuilder();
    },

    /**
     * 1. Delete Actor Confirmation Modal
     */
    initDeleteActorModal() {
        const backdrop = document.getElementById('deleteModalBackdrop');
        const targetNameEl = document.getElementById('deleteTargetActorName');
        const deleteForm = document.getElementById('deleteActorForm');
        const btnCancel = document.getElementById('btnCancelDelete');

        if (!backdrop || !deleteForm) return;

        document.querySelectorAll('.js-btn-delete').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.preventDefault();
                const actorUuid = btn.getAttribute('data-actor-uuid');
                const actorName = btn.getAttribute('data-actor-name');

                deleteForm.action = `/camp/${actorUuid}`;
                if (targetNameEl) {
                    targetNameEl.textContent = actorName;
                }

                backdrop.style.display = 'flex';
            });
        });

        if (btnCancel) {
            btnCancel.addEventListener('click', () => {
                backdrop.style.display = 'none';
            });
        }

        backdrop.addEventListener('click', (e) => {
            if (e.target === backdrop) {
                backdrop.style.display = 'none';
            }
        });
    },

    /**
     * 2. Create Actor Confirmation Modal
     */
    initCreateConfirmation() {
        const form = document.getElementById('createActorForm');
        const btnTrigger = document.getElementById('btnTriggerCreateConfirm');
        const modal = document.getElementById('createConfirmModal');
        const btnCancel = document.getElementById('btnCancelCreate');
        const btnProceed = document.getElementById('btnProceedCreate');

        if (!form || !btnTrigger || !modal) return;

        btnTrigger.addEventListener('click', (e) => {
            e.preventDefault();
            // Trigger native HTML5 validation first
            if (!form.checkValidity()) {
                form.reportValidity();
                return;
            }
            modal.style.display = 'flex';
        });

        if (btnCancel) {
            btnCancel.addEventListener('click', () => {
                modal.style.display = 'none';
            });
        }

        if (btnProceed) {
            btnProceed.addEventListener('click', () => {
                modal.style.display = 'none';
                form.submit();
            });
        }

        modal.addEventListener('click', (e) => {
            if (e.target === modal) modal.style.display = 'none';
        });
    },

    /**
     * 3. Edit Actor Confirmation Modal
     */
    initEditConfirmation() {
        const form = document.getElementById('editActorForm');
        const btnTrigger = document.getElementById('btnTriggerEditConfirm');
        const modal = document.getElementById('editConfirmModal');
        const btnCancel = document.getElementById('btnCancelEdit');
        const btnProceed = document.getElementById('btnProceedEdit');

        if (!form || !btnTrigger || !modal) return;

        btnTrigger.addEventListener('click', (e) => {
            e.preventDefault();
            if (!form.checkValidity()) {
                form.reportValidity();
                return;
            }
            modal.style.display = 'flex';
        });

        if (btnCancel) {
            btnCancel.addEventListener('click', () => {
                modal.style.display = 'none';
            });
        }

        if (btnProceed) {
            btnProceed.addEventListener('click', () => {
                modal.style.display = 'none';
                form.submit();
            });
        }

        modal.addEventListener('click', (e) => {
            if (e.target === modal) modal.style.display = 'none';
        });
    },

    /**
     * 4. Multiple Face Image Selection & Management
     */
    initFaceImageManagement() {
        const fileInput = document.getElementById('faceImagesInput');
        const dropzone = document.getElementById('facesDropzone');
        const previewContainer = document.getElementById('selectedFilesContainer');
        const countText = document.getElementById('selectedCountText');
        const grid = document.getElementById('selectedThumbnailsGrid');
        const btnClear = document.getElementById('btnClearSelection');
        const btnUploadTrigger = document.getElementById('btnTriggerUploadConfirm');
        const uploadModal = document.getElementById('uploadConfirmModal');
        const uploadCountSummary = document.getElementById('uploadCountSummary');
        const btnCancelUpload = document.getElementById('btnCancelUpload');
        const btnProceedUpload = document.getElementById('btnProceedUpload');
        const uploadForm = document.getElementById('uploadFacesForm');

        // Delete face image modal elements
        const deleteFaceModal = document.getElementById('deleteFaceModal');
        const deleteTargetFaceName = document.getElementById('deleteTargetFaceName');
        const deleteFaceForm = document.getElementById('deleteFaceForm');
        const btnCancelDeleteFace = document.getElementById('btnCancelDeleteFace');

            if (fileInput) {
            fileInput.addEventListener('change', () => {
                this.renderSelectedFiles(fileInput.files, previewContainer, countText, grid, btnUploadTrigger, fileInput);
            });

            // Clear selection confirmation
            const clearSelectionModal = document.getElementById('clearSelectionModal');
            const btnCancelClearSelection = document.getElementById('btnCancelClearSelection');
            const btnProceedClearSelection = document.getElementById('btnProceedClearSelection');

            if (btnClear && clearSelectionModal) {
                btnClear.addEventListener('click', () => {
                    clearSelectionModal.style.display = 'flex';
                });

                if (btnCancelClearSelection) {
                    btnCancelClearSelection.addEventListener('click', () => {
                        clearSelectionModal.style.display = 'none';
                    });
                }

                if (btnProceedClearSelection) {
                    btnProceedClearSelection.addEventListener('click', () => {
                        fileInput.value = '';
                        this.renderSelectedFiles(fileInput.files, previewContainer, countText, grid, btnUploadTrigger, fileInput);
                        clearSelectionModal.style.display = 'none';
                    });
                }

                clearSelectionModal.addEventListener('click', (e) => {
                    if (e.target === clearSelectionModal) clearSelectionModal.style.display = 'none';
                });
            }

            // Drag & Drop visual state
            if (dropzone) {
                ['dragenter', 'dragover'].forEach(eventName => {
                    dropzone.addEventListener(eventName, (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        dropzone.classList.add('dragover');
                    });
                });

                ['dragleave', 'drop'].forEach(eventName => {
                    dropzone.addEventListener(eventName, (e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        dropzone.classList.remove('dragover');
                        
                        if (eventName === 'drop' && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                            fileInput.files = e.dataTransfer.files;
                            const event = new Event('change', { bubbles: true });
                            fileInput.dispatchEvent(event);
                        }
                    });
                });
            }

            // Upload confirmation modal
            if (btnUploadTrigger && uploadModal && uploadForm) {
                btnUploadTrigger.addEventListener('click', (e) => {
                    e.preventDefault();
                    const count = fileInput.files ? fileInput.files.length : 0;
                    if (count === 0) return;

                    if (uploadCountSummary) {
                        uploadCountSummary.textContent = `${count} ${count === 1 ? 'image' : 'images'} will be uploaded.`;
                    }
                    uploadModal.style.display = 'flex';
                });

                if (btnCancelUpload) {
                    btnCancelUpload.addEventListener('click', () => {
                        uploadModal.style.display = 'none';
                    });
                }

                if (btnProceedUpload) {
                    btnProceedUpload.addEventListener('click', () => {
                        uploadModal.style.display = 'none';
                        uploadForm.submit();
                    });
                }

                uploadModal.addEventListener('click', (e) => {
                    if (e.target === uploadModal) uploadModal.style.display = 'none';
                });
            }
        }

        // Handle single & multi-select face deletion
        this.initExistingFacesMultiSelect(deleteFaceModal, deleteTargetFaceName, deleteFaceForm, btnCancelDeleteFace);
    },

    initExistingFacesMultiSelect(deleteFaceModal, deleteTargetFaceName, deleteFaceForm, btnCancelDeleteFace) {
        const gallerySection = document.getElementById('faceGallerySection');
        const btnToggleMulti = document.getElementById('btnToggleSelectMultiple');
        const btnCancelMulti = document.getElementById('btnCancelMultiSelect');
        const deleteMultipleModal = document.getElementById('deleteMultipleFacesModal');
        const deleteMultipleTitle = document.getElementById('deleteMultipleModalTitle');
        const deleteMultiplePrompt = document.getElementById('deleteMultiplePrompt');
        const deleteMultipleCountTarget = document.getElementById('deleteMultipleCountTarget');
        const deleteMultipleInputs = document.getElementById('deleteMultipleInputs');
        const btnCancelDeleteMultiple = document.getElementById('btnCancelDeleteMultiple');

        let isMultiSelectMode = false;
        const selectedUuids = new Set();

        const syncMultiSelectUI = () => {
            if (gallerySection) {
                gallerySection.classList.toggle('multi-select-active', isMultiSelectMode);
            }

            if (btnToggleMulti) {
                btnToggleMulti.classList.toggle('btn-delete-all-mode', isMultiSelectMode);
                if (!isMultiSelectMode) {
                    btnToggleMulti.textContent = 'Select Multiple';
                } else {
                    btnToggleMulti.textContent = selectedUuids.size > 0
                        ? `Delete All (${selectedUuids.size})`
                        : 'Delete All';
                }
            }

            if (btnCancelMulti) {
                btnCancelMulti.style.display = isMultiSelectMode ? 'inline-flex' : 'none';
            }

            document.querySelectorAll('.face-gallery-item').forEach(card => {
                const btn = card.querySelector('.js-btn-delete-face');
                if (!btn) return;
                const uuid = btn.getAttribute('data-image-uuid');
                const labelEl = btn.querySelector('.js-face-btn-label');

                if (!isMultiSelectMode) {
                    card.classList.remove('is-selected');
                    if (labelEl) labelEl.textContent = 'Delete';
                    btn.title = 'Delete Face Image';
                } else {
                    const isSelected = selectedUuids.has(uuid);
                    card.classList.toggle('is-selected', isSelected);
                    if (labelEl) labelEl.textContent = isSelected ? 'Selected' : 'Select';
                    btn.title = isSelected ? 'Selected for deletion' : 'Select Face Image';
                }
            });
        };

        const toggleSelection = (uuid) => {
            if (!uuid) return;
            if (selectedUuids.has(uuid)) {
                selectedUuids.delete(uuid);
            } else {
                selectedUuids.add(uuid);
            }
            syncMultiSelectUI();
        };

        document.querySelectorAll('.face-gallery-item').forEach(card => {
            card.addEventListener('click', (e) => {
                if (!isMultiSelectMode) return;
                if (e.target.closest('.js-btn-delete-face')) return;
                const btn = card.querySelector('.js-btn-delete-face');
                if (btn) toggleSelection(btn.getAttribute('data-image-uuid'));
            });
        });

        document.querySelectorAll('.js-btn-delete-face').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();

                const imageUuid = btn.getAttribute('data-image-uuid');
                if (isMultiSelectMode) {
                    toggleSelection(imageUuid);
                    return;
                }

                if (deleteFaceModal && deleteFaceForm) {
                    const actorUuid = btn.getAttribute('data-actor-uuid');
                    const imageName = btn.getAttribute('data-image-name');
                    deleteFaceForm.action = `/camp/${actorUuid}/faces/${imageUuid}`;
                    if (deleteTargetFaceName) {
                        deleteTargetFaceName.textContent = imageName;
                    }
                    deleteFaceModal.style.display = 'flex';
                }
            });
        });

        if (btnCancelDeleteFace && deleteFaceModal) {
            btnCancelDeleteFace.addEventListener('click', () => {
                deleteFaceModal.style.display = 'none';
            });
            deleteFaceModal.addEventListener('click', (e) => {
                if (e.target === deleteFaceModal) deleteFaceModal.style.display = 'none';
            });
        }

        if (btnToggleMulti) {
            btnToggleMulti.addEventListener('click', () => {
                if (!isMultiSelectMode) {
                    isMultiSelectMode = true;
                    selectedUuids.clear();
                    syncMultiSelectUI();
                    return;
                }

                const allUuids = Array.from(document.querySelectorAll('.js-btn-delete-face'))
                    .map(b => b.getAttribute('data-image-uuid'))
                    .filter(Boolean);
                const targets = selectedUuids.size > 0 ? Array.from(selectedUuids) : allUuids;
                if (targets.length === 0 || !deleteMultipleModal || !deleteMultipleInputs) return;

                deleteMultipleInputs.innerHTML = '';
                targets.forEach(uuid => {
                    const input = document.createElement('input');
                    input.type = 'hidden';
                    input.name = 'image_uuids[]';
                    input.value = uuid;
                    deleteMultipleInputs.appendChild(input);
                });

                const deletingSelected = selectedUuids.size > 0;
                if (deleteMultipleTitle) {
                    deleteMultipleTitle.textContent = deletingSelected
                        ? 'Delete Selected Face Images'
                        : 'Delete All Face Images';
                }
                if (deleteMultiplePrompt) {
                    deleteMultiplePrompt.textContent = deletingSelected
                        ? `Are you sure you want to delete ${targets.length} selected face ${targets.length === 1 ? 'image' : 'images'}?`
                        : 'Are you sure you want to delete ALL face images for this actor?';
                }
                if (deleteMultipleCountTarget) {
                    deleteMultipleCountTarget.textContent = deletingSelected
                        ? `${targets.length} of ${allUuids.length} images selected`
                        : `${targets.length} face ${targets.length === 1 ? 'image' : 'images'} will be deleted`;
                }

                deleteMultipleModal.style.display = 'flex';
            });
        }

        if (btnCancelMulti) {
            btnCancelMulti.addEventListener('click', () => {
                isMultiSelectMode = false;
                selectedUuids.clear();
                syncMultiSelectUI();
            });
        }

        if (btnCancelDeleteMultiple && deleteMultipleModal) {
            btnCancelDeleteMultiple.addEventListener('click', () => {
                deleteMultipleModal.style.display = 'none';
            });
            deleteMultipleModal.addEventListener('click', (e) => {
                if (e.target === deleteMultipleModal) deleteMultipleModal.style.display = 'none';
            });
        }
    },

    renderSelectedFiles(files, container, countText, grid, btnTrigger, fileInput) {
        if (!container || !countText || !grid) return;

        grid.innerHTML = '';
        const count = files ? files.length : 0;

        if (count === 0) {
            container.style.display = 'none';
            if (btnTrigger) btnTrigger.disabled = true;
            return;
        }

        container.style.display = 'block';
        countText.textContent = `${count} ${count === 1 ? 'image' : 'images'} selected`;
        if (btnTrigger) btnTrigger.disabled = false;

        Array.from(files).forEach((file, index) => {
            const item = document.createElement('div');
            item.className = 'selected-thumb-item';
            item.style.position = 'relative';

            const img = document.createElement('img');
            img.src = URL.createObjectURL(file);
            img.alt = file.name;
            img.title = file.name;
            
            const removeBtn = document.createElement('button');
            removeBtn.type = 'button';
            removeBtn.innerHTML = '&times;';
            removeBtn.className = 'btn-remove-thumb';
            removeBtn.style.position = 'absolute';
            removeBtn.style.top = '-8px';
            removeBtn.style.right = '-8px';
            removeBtn.style.background = '#e74c3c';
            removeBtn.style.color = '#fff';
            removeBtn.style.border = 'none';
            removeBtn.style.borderRadius = '50%';
            removeBtn.style.width = '24px';
            removeBtn.style.height = '24px';
            removeBtn.style.cursor = 'pointer';
            removeBtn.style.display = 'flex';
            removeBtn.style.alignItems = 'center';
            removeBtn.style.justifyContent = 'center';
            removeBtn.style.fontSize = '18px';
            removeBtn.style.lineHeight = '1';
            removeBtn.style.boxShadow = '0 2px 4px rgba(0,0,0,0.2)';
            removeBtn.style.zIndex = '10';

            removeBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                if (fileInput) {
                    const dt = new DataTransfer();
                    const newFiles = Array.from(fileInput.files);
                    newFiles.splice(index, 1);
                    newFiles.forEach(f => dt.items.add(f));
                    fileInput.files = dt.files;
                    
                    // Trigger re-render directly to maintain state
                    this.renderSelectedFiles(fileInput.files, container, countText, grid, btnTrigger, fileInput);
                }
            });

            item.appendChild(img);
            item.appendChild(removeBtn);
            grid.appendChild(item);
        });
    },

    /**
     * 5. Age Calculator from Birth Date
     */
    initAgeCalculator() {
        const birthDateInput = document.getElementById('birth_date');
        const ageInput = document.getElementById('age');

        if (!birthDateInput || !ageInput) return;

        birthDateInput.addEventListener('change', () => {
            const dateVal = birthDateInput.value;
            if (!dateVal) return;

            const birthDate = new Date(dateVal);
            const today = new Date();

            let age = today.getFullYear() - birthDate.getFullYear();
            const monthDiff = today.getMonth() - birthDate.getMonth();

            if (monthDiff < 0 || (monthDiff === 0 && today.getDate() < birthDate.getDate())) {
                age--;
            }

            if (age >= 0 && age <= 150) {
                ageInput.value = age;
            }
        });
    },

    /**
     * 6. Profile Photo Preview
     */
    initPhotoPreview() {
        const photoInput = document.getElementById('photo');
        const previewWrap = document.getElementById('photoPreviewContainer');
        const previewImg = document.getElementById('photoPreviewImg');
        const previewName = document.getElementById('photoPreviewName');

        if (!photoInput || !previewWrap || !previewImg) return;

        photoInput.addEventListener('change', () => {
            const file = photoInput.files && photoInput.files[0];
            if (file) {
                previewImg.src = URL.createObjectURL(file);
                if (previewName) previewName.textContent = file.name;
                previewWrap.style.display = 'flex';
            } else {
                previewWrap.style.display = 'none';
            }
        });
    },

    /**
     * 7. Dynamic Filmography Row Builder (Create Actor Page)
     */
    initFilmographyBuilder() {
        const container = document.getElementById('filmographyRowsContainer');
        const btnAdd = document.getElementById('btnAddFilmographyRow');
        if (!container || !btnAdd) return;

        let nextIndex = container.querySelectorAll('.filmography-form-row').length;

        const bindRemove = (btn) => {
            btn.addEventListener('click', () => {
                const rows = container.querySelectorAll('.filmography-form-row');
                const targetRow = btn.closest('.filmography-form-row');
                if (!targetRow) return;

                if (rows.length <= 1) {
                    targetRow.querySelectorAll('input').forEach(inp => { inp.value = ''; });
                    return;
                }
                targetRow.remove();
            });
        };

        container.querySelectorAll('.js-remove-filmography-row').forEach(bindRemove);

        btnAdd.addEventListener('click', () => {
            const idx = nextIndex++;
            const row = document.createElement('div');
            row.className = 'filmography-form-row';
            row.setAttribute('data-row-index', String(idx));
            row.innerHTML = `
                <input type="text" name="filmography[${idx}][movie_title]" class="form-input" placeholder="Movie Title (e.g. Sekawan Limo)">
                <input type="text" name="filmography[${idx}][character_name]" class="form-input" placeholder="Character Role (e.g. Bagas)">
                <input type="number" name="filmography[${idx}][release_year]" class="form-input" placeholder="Year (e.g. 2024)" min="1900" max="2100">
                <input type="text" name="filmography[${idx}][genre]" class="form-input" placeholder="Genre (optional)">
                <button type="button" class="btn-action btn-delete js-remove-filmography-row" title="Remove row">&times;</button>
            `;
            container.appendChild(row);
            const removeBtn = row.querySelector('.js-remove-filmography-row');
            if (removeBtn) bindRemove(removeBtn);
        });
    }
};
