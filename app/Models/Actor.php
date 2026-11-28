<?php

namespace App\Models;

use App\Traits\HasUuid;
use Carbon\Carbon;
use Illuminate\Database\Eloquent\Factories\HasFactory;
use Illuminate\Database\Eloquent\Model;
use Illuminate\Database\Eloquent\Relations\HasMany;
use Illuminate\Support\Facades\Storage;

class Actor extends Model
{
    use HasFactory, HasUuid;

    protected $fillable = [
        'uuid',
        'full_name',
        'birth_date',
        'birth_place',
        'age',
        'gender',
        'photo',
        'biography',
        'instagram',
        'wikipedia',
        'imdb',
        'is_detected',
        'current_character_name',
        'detected_window_title',
    ];

    /**
     * Get characters played by the actor (legacy).
     */
    public function characters(): HasMany
    {
        return $this->hasMany(Character::class, 'actor_id');
    }

    /**
     * Get the movie roles (character per film) for this actor.
     */
    public function roles(): HasMany
    {
        return $this->hasMany(ActorRole::class, 'actor_id');
    }

    /**
     * Get the multiple face images for this actor.
     */
    public function images(): HasMany
    {
        return $this->hasMany(ActorImage::class, 'actor_id');
    }

    /**
     * Menghitung otomatis usia dari tanggal lahir apabila kolom age belum diisi.
     */
    public function getAgeAttribute($value): ?int
    {
        if ($value !== null && $value !== '') {
            return (int) $value;
        }

        if (!empty($this->attributes['birth_date'])) {
            return Carbon::parse($this->attributes['birth_date'])->age;
        }

        return null;
    }

    /**
     * Get English label for gender to maintain English UI standard.
     */
    public function getGenderLabelAttribute(): string
    {
        return match (strtolower(trim((string)$this->gender))) {
            'laki-laki', 'male' => 'Male',
            'perempuan', 'female' => 'Female',
            default => $this->gender ?: '-'
        };
    }

    /**
     * Get the accessible public URL for the actor's profile photo.
     */
    public function getPhotoUrlAttribute(): string
    {
        if (!empty($this->photo)) {
            if (str_starts_with($this->photo, 'http://') || str_starts_with($this->photo, 'https://')) {
                return $this->photo;
            }
            if (Storage::disk('public')->exists($this->photo)) {
                return asset('storage/' . $this->photo);
            }
            if (Storage::disk('public')->exists('actors/' . $this->photo)) {
                return asset('storage/actors/' . $this->photo);
            }
        }

        $firstImage = $this->relationLoaded('images')
            ? $this->images->first()
            : $this->images()->first();

        if ($firstImage && Storage::disk('public')->exists($firstImage->image)) {
            return asset('storage/' . $firstImage->image);
        }

        return 'https://ui-avatars.com/api/?name=' . urlencode($this->full_name) . '&background=0D1321&color=165DFF&size=400';
    }
}
