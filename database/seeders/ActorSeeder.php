<?php

namespace Database\Seeders;

use App\Models\Actor;
use Carbon\Carbon;
use Illuminate\Database\Seeder;

class ActorSeeder extends Seeder
{
    /**
     * Menyimpan seluruh aktor terdaftar IndoLens beserta biodata lengkap, usia otomatis, dan tautan resmi Instagram, Wikipedia, serta IMDb ke tabel actors MySQL.
     */
    public function run(): void
    {
        $actors = [
            [
                'id' => 1,
                'full_name' => 'Bayu Eko Moektito',
                'birth_date' => '1993-11-13',
                'birth_place' => 'Malang, Jawa Timur',
                'age' => Carbon::parse('1993-11-13')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/1-bayu-eko-moektito/profile-bayu-eko-moektito.jpg',
                'biography' => 'Bayu Eko Moektito adalah seorang aktor, sutradara, komedian, dan kreator konten Indonesia asal Malang. Ia dikenal luas berkat peran utamanya sebagai Bayu dalam seri film Yowis Ben dan Bagas dalam Sekawan Limo.',
                'instagram' => 'https://www.instagram.com/moektito/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Bayu_Eko_Moektito',
                'imdb' => 'https://www.imdb.com/name/nm8662914/',
            ],
            [
                'id' => 2,
                'full_name' => 'Brandon Salim',
                'birth_date' => '1996-09-19',
                'birth_place' => 'Jakarta, Indonesia',
                'age' => Carbon::parse('1996-09-19')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/2-brandon-salim/profile-brandon-salim.jpg',
                'biography' => 'Brandon Salim adalah aktor, musisi, dan model berkebangsaan Indonesia. Ia dikenal luas lewat perannya sebagai Nando (pemain kibor band Yowis Ben) dalam tetralogi film Yowis Ben serta tampil dalam Winter in Tokyo dan The Underdogs.',
                'instagram' => 'https://www.instagram.com/brandonsalim/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Brandon_Salim',
                'imdb' => 'https://www.imdb.com/name/nm7646570/',
            ],
            [
                'id' => 3,
                'full_name' => 'Iko Uwais',
                'birth_date' => '1983-02-12',
                'birth_place' => 'Jakarta, Indonesia',
                'age' => Carbon::parse('1983-02-12')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/3-iko-uwais/profile-iko-uwais.jpg',
                'biography' => 'Iko Uwais (Uwais Qorny) adalah aktor laga, koreografer bela diri, dan pesilat Indonesia yang mendunia lewat seni bela diri pencak silat. Ia meraih pengakuan internasional melalui film Merantau, The Raid, Headshot, dan The Night Comes for Us.',
                'instagram' => 'https://www.instagram.com/iko.uwais/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Iko_Uwais',
                'imdb' => 'https://www.imdb.com/name/nm3299397/',
            ],
            [
                'id' => 4,
                'full_name' => 'Joshua Suherman',
                'birth_date' => '1992-11-03',
                'birth_place' => 'Surabaya, Jawa Timur',
                'age' => Carbon::parse('1992-11-03')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/4-joshua-suherman/profile-joshua-suherman.jpg',
                'biography' => 'Joshua Suherman adalah aktor, pelawak tunggal, dan mantan penyanyi cilik Indonesia. Mengawali ketenaran lewat film Joshua Oh Joshua, ia kemudian memerankan tokoh Doni Suhermanto dalam seri film Yowis Ben serta membintangi Tendangan dari Langit dan Ganjil Genap.',
                'instagram' => 'https://www.instagram.com/jojosuherman/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Joshua_Suherman',
                'imdb' => 'https://www.imdb.com/name/nm1235505/',
            ],
            [
                'id' => 5,
                'full_name' => 'Reza Rahadian',
                'birth_date' => '1987-03-05',
                'birth_place' => 'Bogor, Jawa Barat',
                'age' => Carbon::parse('1987-03-05')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/5-reza-rahadian/profile-reza-rahadian.jpg',
                'biography' => 'Reza Rahadian Matulessy adalah aktor papan atas Indonesia peraih berbagai penghargaan Piala Citra Festival Film Indonesia. Ia dikenal lewat akting transformatifnya sebagai B. J. Habibie dalam Habibie & Ainun, Bossman dalam My Stupid Boss, serta Aris dalam Layangan Putus.',
                'instagram' => 'https://www.instagram.com/officialpilarez/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Reza_Rahadian',
                'imdb' => 'https://www.imdb.com/name/nm3024307/',
            ],
            [
                'id' => 6,
                'full_name' => 'Tutus Thomson',
                'birth_date' => '1992-08-11',
                'birth_place' => 'Malang, Jawa Timur',
                'age' => Carbon::parse('1992-08-11')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/6-tutus-thomson/profile-tutus-thomson.jpg',
                'biography' => 'Tutus Lakalungkar, yang dikenal dengan nama panggung Tutus Thomson, adalah musisi (drummer) dan aktor Indonesia asal Malang. Ia mulai dikenal luas publik lewat perannya sebagai Yayan si drummer dalam seri film Yowis Ben 1 hingga Yowis Ben Finale.',
                'instagram' => 'https://www.instagram.com/tutusthomson/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Tutus_Thomson',
                'imdb' => 'https://www.imdb.com/name/nm9638597/',
            ],
            [
                'id' => 7,
                'full_name' => 'Yudha Keling',
                'birth_date' => '1994-02-28',
                'birth_place' => 'Jakarta, Indonesia',
                'age' => Carbon::parse('1994-02-28')->age,
                'gender' => 'Laki-laki',
                'photo' => 'actor-images/7-yudha-keling/profile-yudha-keling.jpg',
                'biography' => 'Yudha Keling adalah pelawak tunggal (komika), aktor, dan kreator konten Indonesia jebolan Stand Up Comedy Indonesia musim ke-4. Ia turut membintangi sejumlah film layar lebar seperti Koala Kumal, Cek Toko Sebelah, dan After Met You.',
                'instagram' => 'https://www.instagram.com/yudhakhel/',
                'wikipedia' => 'https://id.wikipedia.org/wiki/Yudha_Keling',
                'imdb' => 'https://www.imdb.com/name/nm8504956/',
            ],
        ];

        foreach ($actors as $actorData) {
            $existing = Actor::whereRaw('LOWER(TRIM(full_name)) = ?', [strtolower($actorData['full_name'])])->first();

            if ($existing) {
                // Hanya melengkapi kolom yang masih kosong agar tidak menimpa perubahan yang telah dilakukan pengguna
                $updates = [];
                foreach (collect($actorData)->except(['id', 'full_name'])->all() as $field => $defaultValue) {
                    $currentValue = $existing->getRawOriginal($field);
                    if ($currentValue === null || $currentValue === '') {
                        $updates[$field] = $defaultValue;
                    }
                }
                if (!empty($updates)) {
                    $existing->update($updates);
                }
            } else {
                $newActor = new Actor(collect($actorData)->except(['id'])->all());
                if (!Actor::where('id', $actorData['id'])->exists()) {
                    $newActor->id = $actorData['id'];
                }
                $newActor->save();
            }
        }
    }
}
