<?php

namespace Database\Seeders;

use App\Models\Actor;
use App\Models\ActorRole;
use Illuminate\Database\Seeder;

class ActorRoleSeeder extends Seeder
{
    /**
     * Menyimpan pemetaan kata kunci judul film ke nama karakter aktif pada tabel actor_roles untuk pengenalan kamera live.
     */
    public function run(): void
    {
        $rolesByActor = [
            'Bayu Eko Moektito' => [
                ['movie_keywords' => 'yowis ben', 'character_name' => 'Bayu'],
                ['movie_keywords' => 'sekawan limo', 'character_name' => 'Bagas'],
            ],
            'Brandon Salim' => [
                ['movie_keywords' => 'yowis ben', 'character_name' => 'Nando'],
                ['movie_keywords' => 'winter in tokyo', 'character_name' => 'Tomoyuki'],
                ['movie_keywords' => 'the underdogs', 'character_name' => 'Dio'],
            ],
            'Iko Uwais' => [
                ['movie_keywords' => 'merantau', 'character_name' => 'Yuda'],
                ['movie_keywords' => 'the raid', 'character_name' => 'Rama'],
                ['movie_keywords' => 'headshot', 'character_name' => 'Ishmael / Abdi'],
                ['movie_keywords' => 'the night comes for us', 'character_name' => 'Arian'],
            ],
            'Joshua Suherman' => [
                ['movie_keywords' => 'yowis ben', 'character_name' => 'Doni'],
                ['movie_keywords' => 'joshua oh joshua', 'character_name' => 'Joshua / Jojo'],
                ['movie_keywords' => 'tendangan dari langit', 'character_name' => 'Purnomo'],
                ['movie_keywords' => 'ganjil genap', 'character_name' => 'Nandi'],
            ],
            'Reza Rahadian' => [
                ['movie_keywords' => 'habibie', 'character_name' => 'B. J. Habibie'],
                ['movie_keywords' => 'my stupid boss', 'character_name' => 'Bossman'],
                ['movie_keywords' => 'layangan putus', 'character_name' => 'Aris'],
            ],
            'Tutus Thomson' => [
                ['movie_keywords' => 'yowis ben', 'character_name' => 'Yayan'],
            ],
            'Yudha Keling' => [
                ['movie_keywords' => 'after met you', 'character_name' => 'Herdi'],
                ['movie_keywords' => 'koala kumal', 'character_name' => 'Teman Dika'],
                ['movie_keywords' => 'cek toko sebelah', 'character_name' => 'Pelanggan Toko'],
            ],
        ];

        foreach ($rolesByActor as $actorName => $roles) {
            $actor = Actor::where('full_name', $actorName)->first();
            if (!$actor) {
                continue;
            }

            foreach ($roles as $role) {
                ActorRole::firstOrCreate(
                    ['actor_id' => $actor->id, 'movie_keywords' => $role['movie_keywords']],
                    ['character_name' => $role['character_name']]
                );
            }
        }
    }
}
